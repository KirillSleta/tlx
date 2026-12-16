//! `-gpu-trace FILE DIR`: a counterexample in the GPU explorer's trace format
//! (written here by a compiled tlx run through `TLX_GPU_TRACE_OUT`, as the
//! GPU explorer writes it with `--trace`) is replayed on the exported layout
//! (`TLX_GPU_EXPORT`) and reported as tlx reports the violation or the
//! deadlock; a step that the model does not produce, a wrong invariant, or a
//! deadlock at a state with a successor is refused.

use std::time::Duration;

const SPEC: &str = r#"---- MODULE G ----
EXTENDS Naturals
CONSTANT P
VARIABLES phase, owner
Init == phase = [p \in P |-> "idle"] /\ owner = "none"
Take(p) == phase[p] = "idle" /\ owner = "none" /\ phase' = [phase EXCEPT ![p] = "held"] /\ owner' = p
Drop(p) == phase[p] = "held" /\ phase' = [phase EXCEPT ![p] = "gone"] /\ UNCHANGED owner
Next == \E p \in P : Take(p) \/ Drop(p)
NoOwnerGone == owner = "none" \/ phase[owner] # "gone"
====
"#;

const CFG: &str = "\
CONSTANTS
    P = {a, b}
INIT Init
NEXT Next
INVARIANT NoOwnerGone
CHECK_DEADLOCK FALSE
";

fn run_tlx(dir: &std::path::Path, args: &[&str], env: &[(&str, &str)]) -> tlx_testkit::cli::Run {
    let mut cmd = tlx_testkit::tlx_default!();
    cmd.args(args).dir(dir).envs(env.iter().copied());
    cmd.timeout(Duration::from_secs(90)).run()
}

/// The behavior part of a report: from "The behavior up to this point is:"
/// to the statistics line.
fn behavior(text: &str) -> String {
    text.lines()
        .skip_while(|l| !l.contains("The behavior up to this point is:"))
        .take_while(|l| !l.contains("states generated"))
        .collect::<Vec<_>>()
        .join("\n")
}

/// A compiled run that exports its layout and writes its counterexample in
/// the GPU format; returns its report.
fn search(dir: &std::path::Path) -> tlx_testkit::cli::Run {
    std::fs::write(dir.join("G.tla"), SPEC).unwrap();
    std::fs::write(dir.join("G.cfg"), CFG).unwrap();
    let export = dir.join("export");
    let trace = dir.join("g.trace");
    run_tlx(
        dir,
        &["check", "G.tla", "-tlc", "-workers", "1", "-compile"],
        &[("TLX_GPU_EXPORT", export.to_str().unwrap()), ("TLX_GPU_TRACE_OUT", trace.to_str().unwrap())],
    )
}

#[test]
fn replayed_trace_is_reported_as_the_search_reports_it() {
    let dir = tlx_testkit::TempDir::new("gpu-trace");
    let s = search(&dir);
    assert_eq!(s.code, 12, "{}", s.text());
    assert!(s.stdout.contains("Invariant NoOwnerGone is violated"), "{}", s.text());
    let written = std::fs::read_to_string(dir.join("g.trace")).unwrap();
    assert!(written.starts_with("# tlx-gpu trace v1: words "), "{written}");
    assert_eq!(written.lines().count(), 4, "header and 3 states: {written}");

    let r = run_tlx(&dir, &["check", "G.tla", "-compile", "-gpu-trace", "g.trace", "export"], &[]);
    assert_eq!(r.code, 12, "{}", r.text());
    assert!(r.stdout.contains("Error: Invariant NoOwnerGone is violated."), "{}", r.text());
    let (want, got) = (behavior(&s.stdout), behavior(&r.stdout));
    assert!(want.contains("State 3: <Drop("), "{want}");
    assert_eq!(got, want, "replayed trace differs from the search's");
}

#[test]
fn a_step_the_model_does_not_produce_is_refused() {
    let dir = tlx_testkit::TempDir::new("gpu-trace-bad-step");
    search(&dir);
    let written = std::fs::read_to_string(dir.join("g.trace")).unwrap();
    // Flip the last word of the last state: no successor has these words.
    let mut lines: Vec<String> = written.lines().map(str::to_string).collect();
    let last = lines.last_mut().unwrap();
    let mut fields: Vec<String> = last.split(' ').map(str::to_string).collect();
    let w = u64::from_str_radix(fields.last().unwrap(), 16).unwrap();
    *fields.last_mut().unwrap() = format!("{:016x}", w ^ 1);
    *last = fields.join(" ");
    std::fs::write(dir.join("bad.trace"), lines.join("\n") + "\n").unwrap();

    let r = run_tlx(&dir, &["check", "G.tla", "-compile", "-gpu-trace", "bad.trace", "export"], &[]);
    assert_eq!(r.code, 255, "{}", r.text());
    assert!(r.text().contains("trace step 3: no successor of step 2 by action"), "{}", r.text());
    assert!(!r.stdout.contains("The behavior up to this point is:"), "{}", r.text());
}

#[test]
fn a_wrong_invariant_is_refused() {
    let dir = tlx_testkit::TempDir::new("gpu-trace-bad-inv");
    search(&dir);
    let written = std::fs::read_to_string(dir.join("g.trace")).unwrap();
    std::fs::write(dir.join("noinv.trace"), written.replace("invariant NoOwnerGone", "invariant Missing")).unwrap();
    let r = run_tlx(&dir, &["check", "G.tla", "-compile", "-gpu-trace", "noinv.trace", "export"], &[]);
    assert_eq!(r.code, 255, "{}", r.text());
    assert!(r.text().contains("the spec has no invariant \"Missing\""), "{}", r.text());
}

/// `TLX_GPU_ENABLED_FNS`: the generated enabledness function of every action
/// agrees with the action on every state of the search (`TLX_PARANOID`
/// checks `en_i` against what `act_i` emitted), including actions with
/// several successors and actions that are disabled.
#[test]
fn enabledness_functions_agree_with_the_actions() {
    let dir = tlx_testkit::TempDir::new("gpu-enabled-fns");
    std::fs::write(dir.join("G.tla"), SPEC).unwrap();
    std::fs::write(dir.join("G.cfg"), CFG).unwrap();
    let cache = dir.join("cache");
    let r = run_tlx(
        &dir,
        &["check", "G.tla", "-tlc", "-workers", "1", "-compile"],
        &[("TLX_GPU_ENABLED_FNS", "1"), ("TLX_PARANOID", "1"), ("TLX_NATIVE_SYNC", "1"), ("TLX_CACHE", cache.to_str().unwrap())],
    );
    assert_eq!(r.code, 12, "{}", r.text());
    assert!(!r.text().contains("enabledness of action"), "{}", r.text());
    // The functions exist (the check above is not vacuous).
    let model = std::fs::read_dir(&cache)
        .unwrap()
        .filter_map(|e| std::fs::read_to_string(e.ok()?.path().join("model.c")).ok())
        .find(|src| src.contains("tlx_info"))
        .expect("a generated model.c in the cache");
    assert!(model.contains("int tlx_enabled("), "no tlx_enabled in model.c");
    // One per action of the generated code (tlx splits Next by the values
    // of `\E p \in P`: Take and Drop for each of a, b).
    let actions = model.matches("int act_").count();
    assert!(actions >= 2, "{actions} actions");
    assert_eq!(model.matches("static int en_").count(), actions, "one enabledness function per action");
}

/// `TLX_GPU_EXPORT` writes what the configuration checks besides invariants
/// (`checks` in `meta.txt`), so that an explorer checking invariants only can
/// refuse the rest: `invariants` for the invariant-only configuration, the
/// list of the other checks otherwise.
#[test]
fn export_names_the_checks_of_the_configuration() {
    let dir = tlx_testkit::TempDir::new("gpu-export-checks");
    std::fs::write(
        dir.join("G.tla"),
        SPEC.replace("====", "Live == <>(owner # \"none\")\nStep == [][owner' # \"none\" => owner = \"none\"]_owner\n===="),
    )
    .unwrap();
    let cases: [(&str, &str); 4] = [
        (CFG, "invariants"),
        ("CONSTANTS\n    P = {a, b}\nINIT Init\nNEXT Next\nINVARIANT NoOwnerGone\n", "deadlock"),
        ("CONSTANTS\n    P = {a, b}\nINIT Init\nNEXT Next\nPROPERTY Live\nCHECK_DEADLOCK FALSE\n", "liveness"),
        ("CONSTANTS\n    P = {a, b}\nINIT Init\nNEXT Next\nPROPERTY Step\nCHECK_DEADLOCK FALSE\n", "action-properties"),
    ];
    for (i, (cfg, want)) in cases.iter().enumerate() {
        std::fs::write(dir.join("G.cfg"), cfg).unwrap();
        let export = dir.join(format!("export{i}"));
        run_tlx(&dir, &["check", "G.tla", "-tlc", "-workers", "1", "-compile"], &[("TLX_GPU_EXPORT", export.to_str().unwrap())]);
        let meta = std::fs::read_to_string(export.join("meta.txt")).unwrap();
        assert!(meta.lines().any(|l| l == format!("checks {want}")), "case {i}: want `checks {want}`:\n{meta}");
    }
}

/// The configuration of `SPEC` that checks deadlock and no invariant: after
/// `Take(p)` and `Drop(p)` no action is enabled.
const CFG_DEADLOCK: &str = "\
CONSTANTS
    P = {a, b}
INIT Init
NEXT Next
";

/// A compiled run of `CFG_DEADLOCK` that exports its layout and writes its
/// deadlock trace in the GPU format.
fn search_deadlock(dir: &std::path::Path) -> tlx_testkit::cli::Run {
    std::fs::write(dir.join("G.tla"), SPEC).unwrap();
    std::fs::write(dir.join("G.cfg"), CFG_DEADLOCK).unwrap();
    let export = dir.join("export");
    let trace = dir.join("d.trace");
    run_tlx(
        dir,
        &["check", "G.tla", "-tlc", "-workers", "1", "-compile"],
        &[("TLX_GPU_EXPORT", export.to_str().unwrap()), ("TLX_GPU_TRACE_OUT", trace.to_str().unwrap())],
    )
}

#[test]
fn replayed_deadlock_is_reported_as_the_search_reports_it() {
    let dir = tlx_testkit::TempDir::new("gpu-trace-deadlock");
    let s = search_deadlock(&dir);
    assert_eq!(s.code, 11, "{}", s.text());
    assert!(s.stdout.contains("Deadlock reached"), "{}", s.text());
    let written = std::fs::read_to_string(dir.join("d.trace")).unwrap();
    assert!(written.lines().next().unwrap().ends_with(", deadlock"), "{written}");

    let r = run_tlx(&dir, &["check", "G.tla", "-compile", "-gpu-trace", "d.trace", "export"], &[]);
    assert_eq!(r.code, 11, "{}", r.text());
    assert!(r.stdout.contains("Error: Deadlock reached."), "{}", r.text());
    let (want, got) = (behavior(&s.stdout), behavior(&r.stdout));
    assert!(want.contains("State 3: <Drop("), "{want}");
    assert_eq!(got, want, "replayed trace differs from the search's");
}

/// A deadlock trace cut before its last state ends in a state that has a
/// successor: refused, with no report of a deadlock.
#[test]
fn a_deadlock_at_a_state_with_a_successor_is_refused() {
    let dir = tlx_testkit::TempDir::new("gpu-trace-not-deadlocked");
    search_deadlock(&dir);
    let written = std::fs::read_to_string(dir.join("d.trace")).unwrap();
    let lines: Vec<&str> = written.lines().collect();
    std::fs::write(dir.join("cut.trace"), lines[..lines.len() - 1].join("\n") + "\n").unwrap();
    let r = run_tlx(&dir, &["check", "G.tla", "-compile", "-gpu-trace", "cut.trace", "export"], &[]);
    assert_eq!(r.code, 255, "{}", r.text());
    assert!(r.text().contains("has a successor, the GPU reported a deadlock"), "{}", r.text());
    assert!(!r.stdout.contains("Deadlock reached"), "{}", r.text());
}

/// A deadlock trace replayed against a configuration that does not check
/// deadlock is refused.
#[test]
fn a_deadlock_trace_needs_a_configuration_that_checks_deadlock() {
    let dir = tlx_testkit::TempDir::new("gpu-trace-deadlock-unchecked");
    search_deadlock(&dir);
    std::fs::write(dir.join("G.cfg"), CFG).unwrap();
    let r = run_tlx(&dir, &["check", "G.tla", "-compile", "-gpu-trace", "d.trace", "export"], &[]);
    assert_eq!(r.code, 255, "{}", r.text());
    assert!(r.text().contains("does not check deadlock"), "{}", r.text());
}
