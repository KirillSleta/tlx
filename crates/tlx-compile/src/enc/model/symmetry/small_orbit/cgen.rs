//! C generation for a [`SmallOrbitTable`]: the canonicalizer as straight-line
//! code with the table's constants in it, compiled into its own shared
//! library through the model build cache (`tlx_native::build`).
//!
//! `SmallOrbitTable::canonicalize` interprets the table: for each permutation
//! it walks the word permutation ops and, for wide variables, the recursive
//! `PermPlan` of every plan group. On a model whose state is wider than the
//! C ABI's orbit limit (`ORBIT_MAX_WORDS`) or has plan groups, every successor
//! takes that path (`small_orbit_fp_cb`) and canonicalization dominates the
//! run. The generated function computes the same least image in the same
//! permutation order with the same pruning, so it is bit-exact with
//! `canonicalize`; `SmallOrbitTable::orbit_fp` checks that on the first
//! states it sees before trusting it (see `NativeOrbit`).

use std::fmt::Write;

use tlx_layout::permute::{FlatOp, PermPlan, WordPerm, WordPermPool};

use super::SmallOrbitTable;

/// Generated C source of `uint64_t tlx_orbit_canon(const uint64_t *s, uint64_t *best)`,
/// or `None` if a plan kind has no C form (sorted collections, maps, handles).
pub(super) fn c_source(t: &SmallOrbitTable) -> Option<String> {
    let mut g = Gen { tables: String::new(), n_tables: 0, uid: 0 };
    let w = t.layout_words;
    let p_count = t.num_perms;
    let mut body = String::new();
    writeln!(body, "  uint64_t cand[{w}];").ok()?;
    writeln!(body, "  for (int i = 0; i < {w}; i++) best[i] = s[i];").ok()?;
    let mut touched: Vec<usize> = t.word_offsets.iter().map(|&o| o as usize).collect();
    for (off, words, _) in t.plan_groups.iter() {
        touched.extend(*off..*off + *words);
    }
    touched.sort_unstable();
    touched.dedup();
    for p in 0..p_count {
        writeln!(body, "  do {{ /* permutation {p} */").ok()?;
        body.push_str("    int less = 0;\n");
        for (gi, &off) in t.word_offsets.iter().enumerate() {
            let wp = &t.word_perms[gi * p_count + p];
            let expr = g.word_perm(wp, &t.pool, &format!("s[{off}]"));
            writeln!(body, "    {{ uint64_t c = {expr};").ok()?;
            writeln!(body, "      if (!less) {{ if (c > best[{off}]) break; less = c < best[{off}]; }}").ok()?;
            writeln!(body, "      cand[{off}] = c; }}").ok()?;
        }
        for (off, words, plans) in t.plan_groups.iter() {
            for j in 0..*words {
                writeln!(body, "    cand[{}] = 0;", off + j).ok()?;
            }
            g.plan(&plans[p], &format!("(s + {off})"), &format!("(cand + {off})"), "    ", &mut body)?;
            let label = format!("lt{p}_{off}");
            body.push_str("    if (!less) {\n");
            for j in 0..*words {
                let k = off + j;
                writeln!(body, "      if (cand[{k}] != best[{k}]) {{ if (cand[{k}] > best[{k}]) break; less = 1; goto {label}; }}").ok()?;
            }
            writeln!(body, "    }}\n    {label}:;").ok()?;
        }
        body.push_str("    if (!less) break;\n    ");
        for &k in &touched {
            write!(body, "best[{k}] = cand[{k}]; ").ok()?;
        }
        body.push_str("\n  } while (0);\n");
    }
    let mut src = String::new();
    src.push_str("/* SYMMETRY canonicalizer generated from a tlx SmallOrbitTable. */\n#include <stdint.h>\n");
    writeln!(src, "#define TLX_ORBIT_WORDS {w}").ok()?;
    src.push_str(&g.tables);
    src.push_str("void tlx_orbit_canon(const uint64_t *s, uint64_t *best) {\n");
    src.push_str(&body);
    src.push_str("}\n");
    Some(src)
}

struct Gen {
    tables: String,
    n_tables: usize,
    uid: usize,
}

impl Gen {
    fn table_u64(&mut self, vals: impl IntoIterator<Item = u64>) -> String {
        let name = format!("ot{}", self.n_tables);
        self.n_tables += 1;
        let v: Vec<String> = vals.into_iter().map(|x| format!("{x}ULL")).collect();
        let _ = writeln!(self.tables, "static const uint64_t {name}[{}] = {{{}}};", v.len().max(1), v.join(","));
        name
    }

    fn table_u8(&mut self, vals: &[u8]) -> String {
        let name = format!("ot{}", self.n_tables);
        self.n_tables += 1;
        let v: Vec<String> = vals.iter().map(u8::to_string).collect();
        let _ = writeln!(self.tables, "static const uint8_t {name}[{}] = {{{}}};", v.len().max(1), v.join(","));
        name
    }

    fn fresh(&mut self, p: &str) -> String {
        self.uid += 1;
        format!("{p}{}", self.uid)
    }

    /// `WordPerm::eval` on `src` (an expression of type `uint64_t`).
    fn word_perm(&mut self, wp: &WordPerm, pool: &WordPermPool, src: &str) -> String {
        let mut parts = vec![format!("({src} & 0x{:x}ULL)", wp.fixed_mask)];
        let (s0, sn) = (wp.shifts_off as usize, wp.shifts_len as usize);
        for op in &pool.shifts()[s0..s0 + sn] {
            let b = format!("({src} & 0x{:x}ULL)", op.src_mask);
            parts.push(match op.shift {
                s if s > 0 => format!("({b} << {s})"),
                s if s < 0 => format!("({b} >> {})", -(s as i32)),
                _ => b,
            });
        }
        let (l0, ln) = (wp.lut8s_off as usize, wp.lut8s_len as usize);
        for op in &pool.lut8s()[l0..l0 + ln] {
            let t = self.table_u8(&pool.lut8_data()[op.lut_idx as usize]);
            parts.push(format!("((uint64_t){t}[(uint8_t)(({src} >> {}) & {})] << {})", op.src_shift, op.mask, op.dst_shift));
        }
        let (w0, wn) = (wp.wide_off as usize, wp.wide_len as usize);
        for op in &pool.wide_ops()[w0..w0 + wn] {
            let (base, len) = (op.data_offset as usize, op.data_len as usize);
            let t = self.table_u64(pool.wide_data()[base..base + len].iter().copied());
            let x = format!("(({src} >> {}) & 0x{:x}ULL)", op.src_shift, op.mask);
            parts.push(format!("(({x} < {len}ULL ? {t}[{x}] : 0ULL) << {})", op.dst_shift));
        }
        parts.join(" | ")
    }

    /// `PermPlan::apply` from `src` to the zeroed `dst` (pointer expressions).
    fn plan(&mut self, p: &PermPlan, src: &str, dst: &str, ind: &str, out: &mut String) -> Option<()> {
        match p {
            PermPlan::Copy(n) => {
                for j in 0..*n {
                    writeln!(out, "{ind}{dst}[{j}] = {src}[{j}];").ok()?;
                }
            }
            PermPlan::Atom(map) => {
                let t = self.table_u64(map.iter().copied());
                writeln!(out, "{ind}{dst}[0] = {t}[{src}[0]];").ok()?;
            }
            PermPlan::Flat(ops) => {
                for op in ops.iter() {
                    self.flat_op(op, src, dst, ind, out)?;
                }
            }
            PermPlan::Bitset { map, words } => {
                for j in 0..*words {
                    writeln!(out, "{ind}{dst}[{j}] = 0;").ok()?;
                }
                for (r, &to) in map.iter().enumerate() {
                    writeln!(out, "{ind}{dst}[{}] |= (({src}[{}] >> {}) & 1ULL) << {};", to / 64, r / 64, r % 64, to % 64).ok()?;
                }
            }
            PermPlan::Slots { src: so, dst: d, plans } => {
                for ((s, t), q) in so.iter().zip(d.iter()).zip(plans.iter()) {
                    self.plan(q, &format!("({src} + {s})"), &format!("({dst} + {t})"), ind, out)?;
                }
            }
            PermPlan::Union { arms, words } => {
                for j in 0..*words {
                    writeln!(out, "{ind}{dst}[{j}] = 0;").ok()?;
                }
                writeln!(out, "{ind}{dst}[0] = {src}[0];").ok()?;
                writeln!(out, "{ind}switch ({src}[0]) {{").ok()?;
                let inner = format!("{ind}  ");
                for (a, q) in arms.iter().enumerate() {
                    writeln!(out, "{ind}case {a}: {{").ok()?;
                    self.plan(q, &format!("({src} + 1)"), &format!("({dst} + 1)"), &inner, out)?;
                    writeln!(out, "{inner}break; }}").ok()?;
                }
                writeln!(out, "{ind}}}").ok()?;
            }
            _ => return None,
        }
        Some(())
    }

    fn flat_op(&mut self, op: &FlatOp, src: &str, dst: &str, ind: &str, out: &mut String) -> Option<()> {
        let mask = |bits: u8| format!("0x{:x}ULL", (1u64 << bits) - 1);
        match op {
            FlatOp::Zero { dst: d, len } => {
                for j in 0..*len {
                    writeln!(out, "{ind}{dst}[{}] = 0;", d + j).ok()?;
                }
            }
            FlatOp::Copy { src: s, dst: d, len } => {
                for j in 0..*len {
                    writeln!(out, "{ind}{dst}[{}] = {src}[{}];", d + j, s + j).ok()?;
                }
            }
            FlatOp::Atom { src: s, dst: d, map } => {
                let t = self.table_u64(map.iter().copied());
                writeln!(out, "{ind}{dst}[{d}] = {t}[{src}[{s}]];").ok()?;
            }
            FlatOp::BitCopy { src: s, dst: d } | FlatOp::BitAtom { src: s, dst: d, .. } | FlatOp::BitPerm { src: s, dst: d, .. } => {
                let v = format!("(({src}[{}] >> {}) & {})", s.word, s.shift, mask(s.bits));
                let r = match op {
                    FlatOp::BitAtom { map, .. } => {
                        let t = self.table_u64(map.iter().copied());
                        format!("{t}[{v}]")
                    }
                    FlatOp::BitPerm { map, .. } => {
                        let (b, r) = (self.fresh("b"), self.fresh("r"));
                        writeln!(out, "{ind}uint64_t {b} = {v}, {r} = 0;").ok()?;
                        for (bit, &to) in map.iter().enumerate() {
                            writeln!(out, "{ind}{r} |= (({b} >> {bit}) & 1ULL) << {to};").ok()?;
                        }
                        r
                    }
                    _ => v,
                };
                writeln!(out, "{ind}{dst}[{}] |= (({r}) & {}) << {};", d.word, mask(d.bits), d.shift).ok()?;
            }
        }
        Some(())
    }
}
