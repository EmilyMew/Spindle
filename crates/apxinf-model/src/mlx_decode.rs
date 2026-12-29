use crate::llm_trait::{GeneratedToken, TokenSequence};
use apxinf_core::{Error, Result, TokenPenalties, TokenSamplingParams, TokenSelection};
use apxinf_mlx::{greedy_token_arrays, Array, Stream};

pub(crate) fn enabled(params: &TokenSamplingParams) -> bool {
    params.selection == TokenSelection::Greedy
        && params.penalties == TokenPenalties::default()
        && !params.return_logprob
        && std::env::var_os("APXINF_MLX_SYNC_DECODE").is_none_or(|value| value != "1")
}

pub(crate) enum DecodeFinish {
    PublishedPosition(usize),
    Invalidated,
}

pub(crate) trait DeviceDecode {
    fn stream(&self) -> &Stream;
    /// Evaluating the returned logits must evaluate every state array updated by this step.
    fn decode(&mut self, token: &Array) -> Result<Array>;
    fn finish_decode(&mut self, outcome: DecodeFinish) -> Result<()>;
}

struct PendingToken {
    feed: Array,
    checked: Array,
}

impl PendingToken {
    fn submit(slot: &mut Option<Self>, logits: &Array, stream: &Stream) -> Result<()> {
        let (feed, checked) = greedy_token_arrays(logits)?;
        let pending = slot.insert(Self { feed, checked });
        stream.async_eval(std::slice::from_ref(&pending.checked))
    }

    fn read(&self) -> Result<GeneratedToken> {
        let bytes = self.checked.to_bytes_ready()?;
        let token_id = u32::from_ne_bytes(
            bytes
                .try_into()
                .map_err(|_| Error::Contract("greedy token must contain one u32"))?,
        );
        if token_id == u32::MAX {
            return Err(Error::Other("all token logits are invalid".into()));
        }
        Ok(GeneratedToken {
            token_id,
            logprob: None,
        })
    }
}

enum Schedule {
    Lookahead {
        successor: Option<PendingToken>,
    },
    OnDemand {
        vocab_size: usize,
        feed: Option<Array>,
    },
}

pub(crate) struct GreedySequence<'a, M: DeviceDecode> {
    model: &'a mut M,
    current: Option<PendingToken>,
    schedule: Schedule,
    prompt_end: usize,
    failed: bool,
    finished: bool,
}

impl<'a, M: DeviceDecode> GreedySequence<'a, M> {
    pub(crate) fn new(model: &'a mut M, first: Array, prompt_end: u32) -> Result<Self> {
        let schedule = Schedule::Lookahead { successor: None };
        Self::start(model, first, prompt_end, schedule)
    }

    fn start(model: &'a mut M, first: Array, prompt_end: u32, schedule: Schedule) -> Result<Self> {
        let mut sequence = Self {
            model,
            current: None,
            schedule,
            prompt_end: prompt_end as usize,
            failed: false,
            finished: false,
        };
        PendingToken::submit(&mut sequence.current, &first, sequence.model.stream())?;
        Ok(sequence)
    }

    /// Keep the device ID until the driver requests another token. A stop at
    /// the publication boundary must not advance KV or touch the expert cache.
    pub(crate) fn on_demand(
        model: &'a mut M,
        first: Array,
        prompt_end: u32,
        vocab_size: usize,
    ) -> Result<Self> {
        let schedule = Schedule::OnDemand {
            vocab_size,
            feed: None,
        };
        Self::start(model, first, prompt_end, schedule)
    }

    fn advance(&mut self, more: bool) -> Result<GeneratedToken> {
        match &mut self.schedule {
            Schedule::Lookahead { successor } => {
                let current = self
                    .current
                    .as_ref()
                    .ok_or(Error::Contract("token sequence exhausted"))?;
                if more {
                    let logits = self.model.decode(&current.feed)?;
                    PendingToken::submit(successor, &logits, self.model.stream())?;
                }
                let token = current.read()?;
                self.current = successor.take();
                Ok(token)
            }
            Schedule::OnDemand { vocab_size, feed } => {
                if let Some(previous) = feed.take() {
                    let logits = self.model.decode(&previous)?;
                    PendingToken::submit(&mut self.current, &logits, self.model.stream())?;
                }
                let current = self
                    .current
                    .take()
                    .ok_or(Error::Contract("token sequence exhausted"))?;
                let token = current.read()?;
                if token.token_id as usize >= *vocab_size {
                    return Err(Error::Contract("greedy token outside active vocabulary"));
                }
                if more {
                    *feed = Some(current.feed);
                }
                Ok(token)
            }
        }
    }
}

impl<M: DeviceDecode> TokenSequence for GreedySequence<'_, M> {
    fn next(&mut self, lookahead: bool) -> Result<GeneratedToken> {
        let result = self.advance(lookahead);
        self.failed |= result.is_err();
        result
    }

    fn finish(mut self: Box<Self>, published: usize) -> Result<()> {
        let outcome = if self.failed {
            DecodeFinish::Invalidated
        } else {
            DecodeFinish::PublishedPosition(self.prompt_end + published.saturating_sub(1))
        };
        let result = self.model.finish_decode(outcome);
        self.finished = true;
        result
    }

    fn overlaps_callbacks(&self) -> bool {
        matches!(self.schedule, Schedule::Lookahead { .. })
    }
}

impl<M: DeviceDecode> Drop for GreedySequence<'_, M> {
    fn drop(&mut self) {
        if !self.finished {
            let _ = self.model.finish_decode(DecodeFinish::Invalidated);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GenerationCancellation, GenerationOptions, LlmInput, LlmTrait, LoadedModel};
    use apxinf_core::{Backend, Device, Tensor, TokenSampler};
    use apxinf_cpu::CpuBackend;
    use apxinf_loader::ModelConfig;
    use std::{cell::RefCell, collections::HashMap, rc::Rc};

    #[derive(Default)]
    struct Observed {
        position: usize,
        enqueues: Vec<(usize, usize)>,
        inputs: Vec<(Array, usize)>,
        finishes: Vec<Option<usize>>,
        resets: usize,
    }

    struct Model {
        stream: Stream,
        observed: Rc<RefCell<Observed>>,
        prompt: usize,
        tokens: Vec<Option<u32>>,
        fail_decode: bool,
        on_demand_vocab: Option<usize>,
    }

    impl Model {
        fn logits(&self, index: usize) -> Result<Array> {
            let mut values = [f32::NEG_INFINITY; 4];
            if let Some(token) = self.tokens[index.min(self.tokens.len() - 1)] {
                values[token as usize] = 1.;
            }
            Array::from_f32(&self.stream, &[1, 4], &values)
        }
    }

    impl DeviceDecode for Model {
        fn stream(&self) -> &Stream {
            &self.stream
        }
        fn decode(&mut self, token: &Array) -> Result<Array> {
            let position = self.observed.borrow().position;
            let counters = self.stream.counters();
            {
                let mut state = self.observed.borrow_mut();
                state.enqueues.push((position, counters.downloads_bytes));
                if self.on_demand_vocab.is_some() {
                    state.inputs.push((token.clone(), counters.uploads_bytes));
                }
            }
            if self.fail_decode {
                return Err(Error::Other("injected decode failure".into()));
            }
            self.observed.borrow_mut().position += 1;
            self.logits(position - self.prompt + 1)
        }
        fn finish_decode(&mut self, outcome: DecodeFinish) -> Result<()> {
            self.stream.synchronize()?;
            let position = match outcome {
                DecodeFinish::PublishedPosition(position) => Some(position),
                DecodeFinish::Invalidated => None,
            };
            let mut observed = self.observed.borrow_mut();
            observed.finishes.push(position);
            if let Some(position) = position {
                if self.on_demand_vocab.is_some() {
                    assert_eq!(position, observed.position, "unexpected speculative step");
                }
                assert!(position <= observed.position && observed.position - position <= 1);
                observed.position = position;
            }
            Ok(())
        }
    }

    impl LlmTrait for Model {
        fn load(_: ModelConfig, _: HashMap<String, Tensor>, _: Device) -> Result<Self> {
            unreachable!()
        }
        fn forward(&mut self, _: &[u32], _: u32) -> Result<Tensor> {
            unreachable!()
        }
        fn backend(&self) -> &dyn Backend {
            &CpuBackend
        }
        fn reset(&mut self) {
            self.observed.borrow_mut().resets += 1;
        }
        fn vocab_size(&self) -> usize {
            4
        }
        fn prefill(&mut self, input: LlmInput<'_>) -> Result<Tensor> {
            self.prompt = input.token_ids.len();
            self.observed.borrow_mut().position = self.prompt;
            Tensor::from_f32(vec![1, 4], &[0.; 4])
        }
        fn token_sequence<'a>(
            &'a mut self,
            _: Tensor,
            _: Box<dyn TokenSampler>,
            _: &TokenSamplingParams,
            prompt_end: u32,
        ) -> Result<Box<dyn TokenSequence + 'a>> {
            let first = self.logits(0)?;
            if let Some(vocab) = self.on_demand_vocab {
                return Ok(Box::new(GreedySequence::on_demand(
                    self, first, prompt_end, vocab,
                )?));
            }
            Ok(Box::new(GreedySequence::new(self, first, prompt_end)?))
        }
    }

    fn loaded(tokens: Vec<Option<u32>>, fail_decode: bool) -> (LoadedModel, Rc<RefCell<Observed>>) {
        fixture(tokens, fail_decode, None)
    }

    fn fixture(
        tokens: Vec<Option<u32>>,
        fail_decode: bool,
        on_demand_vocab: Option<usize>,
    ) -> (LoadedModel, Rc<RefCell<Observed>>) {
        let observed = Rc::new(RefCell::new(Observed::default()));
        let model = Model {
            stream: Stream::cpu().unwrap(),
            observed: observed.clone(),
            prompt: 0,
            tokens,
            fail_decode,
            on_demand_vocab,
        };
        (LoadedModel::text(Box::new(model)), observed)
    }

    #[test]
    fn on_demand_reuses_device_ids_only_after_publication() {
        let (mut model, observed) = fixture(vec![Some(2), Some(3), Some(1)], false, Some(4));
        let mut published = vec![];
        let output = model
            .generate_streaming_with_options(
                LlmInput::text(&[0, 1]),
                &GenerationOptions::greedy(3, None),
                |token| {
                    assert_eq!(observed.borrow().enqueues.len(), published.len());
                    published.push(token.token_id);
                },
            )
            .unwrap();
        assert_eq!(published, vec![2, 3, 1]);
        assert_eq!(output.token_ids(), published);
        let state = observed.borrow();
        assert_eq!(state.enqueues, vec![(2, 4), (3, 8)]);
        assert_eq!(state.finishes, vec![Some(4)]);
        // Read the retained inputs only after generation. Each selection uploads
        // four fixture logits and one invalid-ID marker, with no ID re-upload.
        let inputs: Vec<_> = state
            .inputs
            .iter()
            .map(|(id, bytes)| (id.to_u32_scalar().unwrap(), *bytes))
            .collect();
        assert_eq!(inputs, vec![(2, 20), (3, 40)]);
    }

    #[test]
    fn on_demand_stops_without_decoding_the_last_publication() {
        for (limit, eos, cancel_after, expected) in [
            (1, None, 0, vec![2]),
            (8, Some(2), 0, vec![2]),
            (8, Some(3), 0, vec![2, 3]),
            (8, None, 1, vec![2]),
            (8, None, 2, vec![2, 3]),
        ] {
            let (mut model, observed) = fixture(vec![Some(2), Some(3), None], false, Some(4));
            let cancel = GenerationCancellation::default();
            let mut published = vec![];
            let output = model
                .generate_streaming_cancellable(
                    LlmInput::text(&[0, 1]),
                    &GenerationOptions::greedy(limit, eos),
                    &cancel,
                    |token| {
                        published.push(token.token_id);
                        if published.len() == cancel_after {
                            cancel.cancel();
                        }
                    },
                )
                .unwrap();
            assert_eq!(published, expected);
            assert_eq!(output.token_ids(), expected);
            let state = observed.borrow();
            assert_eq!(state.enqueues.len(), expected.len() - 1);
            assert_eq!(state.finishes, vec![Some(2 + expected.len() - 1)]);
        }
    }

    #[test]
    fn on_demand_errors_preserve_the_published_prefix_and_invalidate() {
        for (tokens, fail_decode, prefix, message) in [
            (vec![None], false, vec![], "all token logits are invalid"),
            (
                vec![Some(2), None],
                false,
                vec![2],
                "all token logits are invalid",
            ),
            (
                vec![Some(2), Some(3)],
                false,
                vec![2],
                "outside active vocabulary",
            ),
            (vec![Some(2)], true, vec![2], "injected decode failure"),
        ] {
            let (mut model, observed) = fixture(tokens, fail_decode, Some(3));
            let mut published = vec![];
            let error = model
                .generate_streaming_with_options(
                    LlmInput::text(&[0, 1]),
                    &GenerationOptions::greedy(4, None),
                    |token| published.push(token.token_id),
                )
                .err()
                .unwrap();
            assert!(error.to_string().contains(message));
            assert_eq!(published, prefix);
            let state = observed.borrow();
            assert_eq!(state.enqueues.len(), prefix.len());
            assert_eq!(state.finishes, vec![None]);
        }
    }

    #[test]
    fn cpu_pipeline_submits_before_read_and_stops_at_budget() {
        let (mut model, observed) = loaded(vec![Some(2), Some(3), Some(1)], false);
        let mut callbacks = vec![];
        let output = model
            .generate_streaming_with_options(
                LlmInput::text(&[0, 1]),
                &GenerationOptions::greedy(3, None),
                |token| callbacks.push(token.token_id),
            )
            .unwrap();
        assert_eq!(output.token_ids(), vec![2, 3, 1]);
        assert_eq!(callbacks, output.token_ids());
        let state = observed.borrow();
        assert_eq!(state.enqueues, vec![(2, 0), (3, 4)]);
        assert_eq!(state.finishes, vec![Some(4)]);
        assert_eq!(state.position, 4);
    }

    #[test]
    fn cpu_pipeline_eos_discards_one_step_and_ignores_unused_invalid_logits() {
        for eos in [2, 3] {
            let tokens = if eos == 2 {
                vec![Some(2), None]
            } else {
                vec![Some(2), Some(3), None]
            };
            let (mut model, observed) = loaded(tokens, false);
            let output = model
                .generate_streaming_with_options(
                    LlmInput::text(&[0, 1]),
                    &GenerationOptions::greedy(8, Some(eos)),
                    |_| {},
                )
                .unwrap();
            let expected = if eos == 2 { vec![2] } else { vec![2, 3] };
            assert_eq!(output.token_ids(), expected);
            let state = observed.borrow();
            assert_eq!(state.enqueues.len(), expected.len());
            assert_eq!(state.finishes, vec![Some(2 + expected.len() - 1)]);
            assert_eq!(state.position, 2 + expected.len() - 1);
        }
    }

    #[test]
    fn cpu_pipeline_cancel_returns_only_published_prefix() {
        let (mut model, observed) = loaded(vec![Some(2), Some(3), Some(1)], false);
        let cancel = GenerationCancellation::default();
        let mut callbacks = vec![];
        let output = model
            .generate_streaming_cancellable(
                LlmInput::text(&[0, 1]),
                &GenerationOptions::greedy(8, None),
                &cancel,
                |token| {
                    callbacks.push(token.token_id);
                    let external = cancel.clone();
                    std::thread::spawn(move || external.cancel())
                        .join()
                        .unwrap();
                },
            )
            .unwrap();
        assert_eq!(callbacks, vec![2]);
        assert_eq!(output.token_ids(), callbacks);
        assert_eq!(observed.borrow().finishes, vec![Some(2)]);
        let output = model
            .generate_streaming_cancellable(
                LlmInput::text(&[0, 1]),
                &GenerationOptions::greedy(8, None),
                &cancel,
                |_| panic!("cancelled callback"),
            )
            .unwrap();
        assert!(output.tokens.is_empty());
        assert_eq!(observed.borrow().resets, 1);
    }

    #[test]
    fn cpu_pipeline_errors_drain_and_invalidate_once() {
        for fail_decode in [false, true] {
            let (mut model, observed) = loaded(vec![None, Some(2)], fail_decode);
            let error = model
                .generate_streaming_with_options(
                    LlmInput::text(&[0, 1]),
                    &GenerationOptions::greedy(8, None),
                    |_| panic!("invalid token published"),
                )
                .err()
                .unwrap();
            assert!(error.to_string().contains(if fail_decode {
                "injected decode failure"
            } else {
                "all token logits are invalid"
            }));
            assert_eq!(observed.borrow().finishes, vec![None]);
        }
    }
}
