use super::{Result, Session};

impl Session<'_> {
    /// One forced token through the engine, returning the greedy next token.
    pub(super) fn acceptance_step(&mut self, input: u32) -> Result<u32> {
        if self.pending.is_some_and(|pending| pending != input) {
            return Err("forced input does not match the pending token".into());
        }
        self.engine.set_tokens(self.pos, &[input])?;
        self.engine.step_inner(self.pos, input, true, true, true)?;
        let next = self.engine.next_token(self.pos + 1)?;
        self.pos += 1;
        self.pending = None;
        Ok(next)
    }
}
