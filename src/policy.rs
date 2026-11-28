mod compile;
mod json;

pub use compile::Compiled;
use serde_json::{Map, Value};
use std::collections::HashSet;
use std::fmt;

const MAX_DOMAIN: usize = 26;
const MAX_FIELDS: usize = 256;
const MAX_RULES: usize = 256;
pub(crate) const MAX_JSON_BYTES: usize = 1024 * 1024;

#[derive(Debug)]
pub struct Error(String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

fn invalid(message: impl Into<String>) -> Error {
    Error(message.into())
}

struct Field {
    name: String,
    domain: Vec<Value>,
}

type Object = Map<String, Value>;

impl Field {
    fn category(&self, value: &Value, location: &str) -> Result<usize> {
        self.domain.iter().position(|v| v == value).ok_or_else(|| {
            invalid(format!(
                "{location}.{}: value outside categorical domain",
                self.name
            ))
        })
    }
}

enum Emit {
    Literal(usize),
    Copy {
        source: usize,
        categories: Vec<usize>,
    },
}

struct Rule {
    when: Vec<(usize, usize)>,
    emit: Vec<Emit>,
}

/// Checked and compiled finite first-match policy.
pub struct Policy {
    inputs: Vec<Field>,
    state_count: usize,
    actions: Vec<Field>,
    rules: Vec<Rule>,
    compiled: Compiled,
}

/// A request validated against its originating policy. The prompt is LM input only.
pub struct Tick<'p> {
    policy: &'p Policy,
    categories: Vec<usize>,
    prompt: String,
}

impl Tick<'_> {
    pub fn prompt(&self) -> &str {
        &self.prompt
    }
}

impl Policy {
    pub fn parse(source: &str) -> Result<Self> {
        let root = parse_json(source)?;
        let root = shape(&root, "policy", &["fields", "rules"])?;
        let definitions = shape(
            &root["fields"],
            "fields",
            &["state", "observation", "action"],
        )?;
        let mut inputs = fields(&definitions["state"], "state")?;
        let state_count = inputs.len();
        inputs.extend(fields(&definitions["observation"], "observation")?);
        let actions = fields(&definitions["action"], "action")?;
        if actions.is_empty() {
            return Err(invalid("action: at least one field is required"));
        }
        let raw = root["rules"]
            .as_array()
            .ok_or_else(|| invalid("rules: expected array"))?;
        if !(1..=MAX_RULES).contains(&raw.len()) {
            return Err(invalid(format!("rules: expected 1–{MAX_RULES} entries")));
        }
        let mut ids = HashSet::new();
        let mut rules = Vec::with_capacity(raw.len());
        for (i, value) in raw.iter().enumerate() {
            let location = format!("rules[{i}]");
            let row = shape(value, &location, &["id", "when", "action", "state"])?;
            let id = row["id"]
                .as_str()
                .filter(|id| !id.is_empty())
                .ok_or_else(|| invalid(format!("{location}.id: expected nonempty string")))?;
            if !ids.insert(id) {
                return Err(invalid(format!("{location}.id: duplicate rule ID {id:?}")));
            }
            let conditions = object(&row["when"], &location)?;
            if conditions.is_empty() != (i == raw.len() - 1) {
                return Err(invalid("exactly the final rule must have empty when"));
            }
            let mut when = Vec::with_capacity(conditions.len());
            for (path, value) in conditions {
                let field = resolve(&inputs, state_count, path, &location)?;
                when.push((field, inputs[field].category(value, &location)?));
            }
            let action = object(&row["action"], &location)?;
            let state = object(&row["state"], &location)?;
            let states = &inputs[..state_count];
            if action.len() != actions.len() || state.keys().any(|key| find(states, key).is_none())
            {
                return Err(invalid(format!(
                    "{location}: invalid action or state fields"
                )));
            }
            let mut emit = Vec::with_capacity(actions.len() + states.len());
            for dest in &actions {
                let value = action.get(&dest.name).ok_or_else(|| {
                    invalid(format!("{location}: missing action field {:?}", dest.name))
                })?;
                emit.push(expression(&inputs, state_count, dest, value, &location)?);
            }
            for (source, dest) in states.iter().enumerate() {
                let value = match state.get(&dest.name) {
                    Some(value) => expression(&inputs, state_count, dest, value, &location)?,
                    None => Emit::Copy {
                        source,
                        categories: (0..dest.domain.len()).collect(),
                    },
                };
                emit.push(value);
            }
            rules.push(Rule { when, emit });
        }
        let compiled = Compiled::new(
            &inputs,
            &rules,
            actions.iter().chain(&inputs[..state_count]),
        )?;
        Ok(Self {
            inputs,
            state_count,
            actions,
            rules,
            compiled,
        })
    }

    pub fn parse_tick(&self, line: &str) -> Result<Tick<'_>> {
        let value = parse_json(line)?;
        let row = shape(&value, "tick", &["state", "observation", "prompt"])?;
        let prompt = row["prompt"]
            .as_str()
            .ok_or_else(|| invalid("tick.prompt: expected string"))?;
        let mut categories = Vec::with_capacity(self.inputs.len());
        for (group, fields) in [
            ("state", &self.inputs[..self.state_count]),
            ("observation", &self.inputs[self.state_count..]),
        ] {
            let values = object(&row[group], group)?;
            if values.len() != fields.len() {
                return Err(invalid(format!("tick.{group}: wrong field set")));
            }
            for field in fields {
                let value = values.get(&field.name).ok_or_else(|| {
                    invalid(format!("tick.{group}: missing field {:?}", field.name))
                })?;
                categories.push(field.category(value, group)?);
            }
        }
        Ok(Tick {
            policy: self,
            categories,
            prompt: prompt.to_owned(),
        })
    }

    pub fn compiled(&self) -> &Compiled {
        &self.compiled
    }

    pub fn encode(&self, tick: &Tick<'_>) -> Vec<f32> {
        assert!(std::ptr::eq(self, tick.policy));
        let mut encoded = vec![0.0; self.compiled.inputs];
        let mut offset = 0;
        for (field, category) in self.inputs.iter().zip(&tick.categories) {
            encoded[offset + category] = 1.0;
            offset += field.domain.len();
        }
        encoded
    }

    pub fn reference(&self, tick: &Tick<'_>) -> Value {
        assert!(std::ptr::eq(self, tick.policy));
        let rule = self
            .rules
            .iter()
            .find(|r| {
                r.when
                    .iter()
                    .all(|&(field, cat)| tick.categories[field] == cat)
            })
            .unwrap();
        self.render(rule.emit.iter().map(|emit| match emit {
            Emit::Literal(category) => *category,
            Emit::Copy { source, categories } => categories[tick.categories[*source]],
        }))
    }

    pub fn decode(&self, categories: &[usize]) -> Result<Value> {
        let groups = &self.compiled.groups;
        if categories.len() != groups.len() {
            return Err(invalid(
                "native policy returned the wrong number of output groups",
            ));
        }
        for (i, (&category, &width)) in categories.iter().zip(groups).enumerate() {
            if category >= width {
                return Err(invalid(format!(
                    "native policy output group {i}: unknown category {category}"
                )));
            }
        }
        Ok(self.render(categories.iter().copied()))
    }

    fn render(&self, categories: impl Iterator<Item = usize>) -> Value {
        let mut categories = categories;
        let mut group = |fields: &[Field]| -> Object {
            fields
                .iter()
                .map(|f| (f.name.clone(), f.domain[categories.next().unwrap()].clone()))
                .collect()
        };
        serde_json::json!({"action": group(&self.actions), "state": group(&self.inputs[..self.state_count])})
    }
}

fn parse_json(source: &str) -> Result<Value> {
    if source.len() > MAX_JSON_BYTES {
        return Err(invalid("policy JSON exceeds 1 MiB"));
    }
    json::parse(source).map_err(|e| invalid(e.to_string()))
}

fn object<'a>(value: &'a Value, location: &str) -> Result<&'a Object> {
    value
        .as_object()
        .ok_or_else(|| invalid(format!("{location}: expected object")))
}

fn shape<'a>(value: &'a Value, location: &str, keys: &[&str]) -> Result<&'a Object> {
    let value = object(value, location)?;
    if value.len() != keys.len() || keys.iter().any(|key| !value.contains_key(*key)) {
        return Err(invalid(format!(
            "{location}: expected exactly {}",
            keys.join(", ")
        )));
    }
    Ok(value)
}

fn fields(value: &Value, group: &str) -> Result<Vec<Field>> {
    let fields = object(value, group)?;
    if fields.len() > MAX_FIELDS {
        return Err(invalid(format!(
            "{group}: too many fields (maximum {MAX_FIELDS})"
        )));
    }
    let mut fields: Vec<_> = fields.iter().collect();
    fields.sort_unstable_by(|a, b| a.0.cmp(b.0));
    fields
        .into_iter()
        .map(|(name, values)| {
            if name.is_empty() || name.contains('.') {
                return Err(invalid(format!("{group}: invalid field name {name:?}")));
            }
            let domain = values
                .as_array()
                .ok_or_else(|| invalid(format!("{group}.{name}: expected array")))?;
            if !(1..=MAX_DOMAIN).contains(&domain.len()) {
                return Err(invalid(format!(
                    "{group}.{name}: expected 1–{MAX_DOMAIN} categories"
                )));
            }
            for (i, value) in domain.iter().enumerate() {
                if !(value.is_boolean() || value.is_number() || value.is_string())
                    || domain[..i].contains(value)
                {
                    return Err(invalid(format!(
                        "{group}.{name}: categories must be distinct booleans, numbers, or strings"
                    )));
                }
            }
            Ok(Field {
                name: name.clone(),
                domain: domain.clone(),
            })
        })
        .collect()
}

fn find(fields: &[Field], name: &str) -> Option<usize> {
    fields
        .binary_search_by(|field| field.name.as_str().cmp(name))
        .ok()
}

fn resolve(inputs: &[Field], state_count: usize, path: &str, location: &str) -> Result<usize> {
    let field = match path.split_once('.') {
        Some(("state", name)) => find(&inputs[..state_count], name),
        Some(("obs", name)) => find(&inputs[state_count..], name).map(|i| state_count + i),
        _ => None,
    };
    field.ok_or_else(|| invalid(format!("{location}: unknown input reference {path:?}")))
}

fn expression(
    inputs: &[Field],
    state_count: usize,
    dest: &Field,
    value: &Value,
    location: &str,
) -> Result<Emit> {
    if value.is_object() {
        let copy = shape(value, location, &["copy"])?;
        let path = copy["copy"]
            .as_str()
            .ok_or_else(|| invalid(format!("{location}.copy: expected input reference")))?;
        let source = resolve(inputs, state_count, path, location)?;
        let categories = inputs[source]
            .domain
            .iter()
            .map(|value| dest.category(value, location))
            .collect::<Result<_>>()?;
        Ok(Emit::Copy { source, categories })
    } else {
        Ok(Emit::Literal(dest.category(value, location)?))
    }
}

#[cfg(test)]
mod tests;
