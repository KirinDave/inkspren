use super::model::{E, FF, HD, NEXP, NH, NKV, NREL, TOPK};

// ----------------------------------------------------------------------------- activation arena (f32 offsets)
#[derive(Clone, Copy)]
pub struct Arena {
    pub q: u32,
    pub gate: u32,
    pub k: u32,
    pub v: u32,
    pub rel: u32,
    pub sink: u32,
    pub kdyn: u32,
    pub vdyn: u32,
    pub attn_g: u32,
    pub inp: [u32; 3],
    pub msg: [u32; 4],
    pub cin: [u32; 3],
    pub ctrlg: [u32; 4],
    pub ssp: [u32; 4],
    pub cat: [u32; 4],
    pub fin: u32,
    pub finc: u32,
    pub fout: u32,
    pub rlog: u32,
    pub sel: u32,
    pub sel_log: u32,
    pub act: u32,
    pub part: u32,
    pub logits: u32,
    pub amax: u32,
    pub loopcd_reference: Option<u32>,
    pub total: u32,
}
pub(super) const N_VEC: usize = 16;

impl Arena {
    pub(super) fn new(max_split: usize, vocab_pad: usize) -> Arena {
        let mut o = (N_VEC * E) as u32;
        let mut take = |n: usize| {
            let r = o;
            o += ((n + 63) / 64 * 64) as u32;
            r
        };
        let q = take(NH * HD);
        let gate = take(NH * HD);
        let k = take(NKV * HD);
        let v = take(NKV * HD);
        let rel = take(NH * NREL);
        let sink = take(NH);
        let kdyn = take(32);
        let vdyn = take(32);
        let attn_g = take(NH * HD);
        let inp = [take(E), take(E), take(E)];
        let msg = [take(E), take(E), take(E), take(E)];
        let cin = [take(E), take(E), take(E)];
        let ctrlg = [take(64), take(64), take(64), take(64)];
        let ssp = [take(128), take(128), take(128), take(128)];
        let cat = [take(2 * E), take(2 * E), take(2 * E), take(2 * E)];
        let fin = take(E);
        let finc = take(E);
        let fout = take(E);
        let rlog = take(NEXP);
        let sel = take(2 * TOPK);
        let sel_log = take(64 * 16);
        let act = take(TOPK * FF);
        let part = take(NH * max_split * (HD + 2));
        let logits = take(vocab_pad);
        let amax = take(2 * 256);
        Arena {
            q,
            gate,
            k,
            v,
            rel,
            sink,
            kdyn,
            vdyn,
            attn_g,
            inp,
            msg,
            cin,
            ctrlg,
            ssp,
            cat,
            fin,
            finc,
            fout,
            rlog,
            sel,
            sel_log,
            act,
            part,
            logits,
            amax,
            loopcd_reference: None,
            total: o,
        }
    }
    pub(super) fn with_loopcd(mut self) -> Self {
        self.loopcd_reference = Some(self.total);
        self.total += (2 * E) as u32;
        self
    }

    pub fn vec(i: usize) -> u32 {
        (i * E) as u32
    }
}

// round-robin vector allocator that never hands out a live vector
#[derive(Clone, Copy)]
pub(super) struct VecAlloc {
    pub(super) next: usize,
    pub(super) n: usize,
}
impl VecAlloc {
    pub(super) fn alloc(&mut self, live: &[usize]) -> usize {
        for _ in 0..self.n {
            let c = self.next;
            self.next = (self.next + 1) % self.n;
            if c != 0 && !live.contains(&c) {
                return c;
            }
        }
        panic!("vector pool exhausted");
    }
}
