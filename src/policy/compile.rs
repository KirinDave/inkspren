use super::{invalid, Emit, Field, Result, Rule};

const MAX_SCRATCH_WORDS: usize = 48 * 1024 / size_of::<f32>();
const MAX_MATRIX_WORDS: usize = 16 * 1024 * 1024 / size_of::<f32>();

/// Row-major weights with bias last in every row. ReLU follows the first three stages.
pub struct Compiled {
    pub inputs: usize,
    pub rules: usize,
    pub gates: usize,
    pub outputs: usize,
    pub groups: Vec<usize>,
    pub matrices: [Vec<f32>; 4],
}

impl Compiled {
    pub(super) fn new<'a>(
        fields: &[Field],
        rules: &[Rule],
        outputs: impl Iterator<Item = &'a Field>,
    ) -> Result<Self> {
        let groups: Vec<_> = outputs.map(|field| field.domain.len()).collect();
        let offsets: Vec<_> = fields
            .iter()
            .map(|field| field.domain.len())
            .scan(0, |offset, width| {
                let start = *offset;
                *offset += width;
                Some(start)
            })
            .collect();
        let input_count = fields.iter().map(|f| f.domain.len()).sum();
        let rule_count = rules.len();
        let gate_count = rules
            .iter()
            .flat_map(|r| &r.emit)
            .try_fold(0usize, |count, emit| {
                count.checked_add(match emit {
                    Emit::Literal(_) => 1,
                    Emit::Copy { categories, .. } => categories.len(),
                })
            })
            .ok_or_else(|| invalid("policy gate count overflow"))?;
        let output_count = groups.iter().sum();
        let shapes = Shapes::checked(input_count, rule_count, gate_count, output_count)?;
        let [mut predicates, mut selects, mut gates, mut scores] =
            shapes.words.map(|n| vec![0.0; n]);
        let [pred_stride, select_stride, gate_stride, score_stride] = shapes.strides;
        let mut gate = 0;
        for (i, rule) in rules.iter().enumerate() {
            let pred = &mut predicates[i * pred_stride..(i + 1) * pred_stride];
            for &(field, category) in &rule.when {
                pred[offsets[field] + category] = 1.0;
            }
            pred[input_count] = 1.0 - rule.when.len() as f32;
            // Subtract every earlier match so only the first matching rule survives ReLU.
            let select = &mut selects[i * select_stride..(i + 1) * select_stride];
            select[..i].fill(-1.0);
            select[i] = 1.0;
            let mut output_offset = 0;
            for (&width, emit) in groups.iter().zip(&rule.emit) {
                let mut add_gate = |source: Option<usize>, category: usize| {
                    let row = &mut gates[gate * gate_stride..(gate + 1) * gate_stride];
                    row[i] = 1.0;
                    if let Some(source) = source {
                        row[rule_count + source] = 1.0;
                        row[gate_stride - 1] = -1.0;
                    }
                    scores[(output_offset + category) * score_stride + gate] = 1.0;
                    gate += 1;
                };
                match emit {
                    Emit::Literal(category) => add_gate(None, *category),
                    Emit::Copy { source, categories } => {
                        for (ordinal, &dest) in categories.iter().enumerate() {
                            add_gate(Some(offsets[*source] + ordinal), dest);
                        }
                    }
                }
                output_offset += width;
            }
        }
        Ok(Self {
            inputs: input_count,
            rules: rule_count,
            gates: gate_count,
            outputs: output_count,
            groups,
            matrices: [predicates, selects, gates, scores],
        })
    }
}

struct Shapes {
    strides: [usize; 4],
    words: [usize; 4],
}

impl Shapes {
    fn checked(inputs: usize, rules: usize, gates: usize, outputs: usize) -> Result<Self> {
        let overflow = || invalid("policy circuit dimensions overflow");
        let intermediates = [inputs, rules, rules, gates, outputs]
            .into_iter()
            .try_fold(0usize, usize::checked_add)
            .ok_or_else(overflow)?;
        if intermediates > MAX_SCRATCH_WORDS {
            return Err(invalid(
                "policy circuit exceeds 48 KiB native scratch limit",
            ));
        }
        let strides = [inputs + 1, rules + 1, rules + inputs + 1, gates + 1];
        let mut words = [0; 4];
        for ((words, rows), stride) in words
            .iter_mut()
            .zip([rules, rules, gates, outputs])
            .zip(strides)
        {
            *words = rows.checked_mul(stride).ok_or_else(overflow)?;
        }
        let total = words
            .into_iter()
            .try_fold(0usize, usize::checked_add)
            .ok_or_else(overflow)?;
        if total > MAX_MATRIX_WORDS {
            return Err(invalid("policy circuit exceeds 16 MiB dense matrix limit"));
        }
        Ok(Self { words, strides })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guards_scratch_dense_and_overflow_independently() {
        assert!(Shapes::checked(1, 1, 1, MAX_SCRATCH_WORDS - 4).is_ok());
        assert!(Shapes::checked(1, 1, 1, MAX_SCRATCH_WORDS - 3).is_err());
        assert!(Shapes::checked(1, 1, 2046, 2046).is_ok());
        assert!(Shapes::checked(1, 1, 2048, 2048).is_err());
        assert!(Shapes::checked(usize::MAX, 1, 1, 1).is_err());
    }
}
