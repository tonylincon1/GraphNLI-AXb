#!/usr/bin/env python3
"""Slide tables for experiment 0014 (partial results allowed), next to the 0011 references.

    poetry run python scripts/make_presentation_0014_tables.py   # writes presentation/tables_0014/*.tex

Same conventions as scripts/make_paper_tables.py: binary MCC x100, mean with the seed SD in small
type, \\best on the best mean per column, dagger = paired Wilcoxon p < .05 against the row marked
as reference (same seeds). Systems with fewer than 10 seeds get their n in the label.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

import make_paper_tables as mpt

ROOT = mpt.ROOT
OUT = ROOT / "presentation" / "tables_0014"
E11, E14 = ROOT / "runs" / "experiment_0011", ROOT / "runs" / "experiment_0014"
mpt.N_SEEDS = 1  # accept partial seed sets

EN, PT = mpt.EN_TESTS, mpt.PT_TESTS
EN_OOD = EN[1:]


def load(exp: Path, pipeline: str, variant: str, tests):
    mpt.EXP = exp
    return mpt.scores([pipeline], variant, tests)


def table(rows, tests, ref: int, midrules=()) -> str:
    """rows: (label, exp, pipeline, variant); ref: index of the reference row for the dagger."""
    data = [load(e, p, v, tests) for _, e, p, v in rows]
    n = len(tests)
    lines = [f"\\begin{{tabular}}{{@{{}}l{'c' * n}@{{}}}}", "\\toprule",
             "Sistema & " + " & ".join(h for _, h, _ in tests) + " \\\\", "\\midrule"]
    cols = {}
    for key, _, _ in tests:
        means = {i: np.mean([s[key] for s in d.values()]) for i, d in enumerate(data)
                 if d and all(s.get(key) is not None for s in d.values())}
        best = max(means, key=means.get) if means else None
        for i, d in enumerate(data):
            if i not in means:
                cols.setdefault(i, []).append("--")
                continue
            mark = ""
            if i > ref and data[ref]:
                p = mpt.paired_p(d, data[ref], key)
                mark = "$^{\\dagger}$" if p is not None and p < 0.05 else ""
            cols.setdefault(i, []).append(mpt.cell([s[key] for s in d.values()], best == i, mark))
    for i, (label, *_rest) in enumerate(rows):
        if i in midrules:
            lines.append("\\midrule")
        k = len(data[i]) if data[i] else 0
        label = label + (f" {{\\tiny($n{{=}}{k}$)}}" if 0 < k < 10 else "")
        lines.append(f"{label} & " + " & ".join(cols[i]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


ALB = "PORTULAN__albertina-900m-portuguese-ptbr-encoder"
XLR = "FacebookAI__xlm-roberta-large"


def ABL(exp, pipeline):
    return [(lab, exp, pipeline, f"coverage_pl_v1_{v}") for lab, v in [
        ("$-$ conflito", "no_conflict"), ("$-$ léxico", "no_symbolic"), ("$-$ atenção", "no_graph"),
        ("$-$ cobertura", "no_coverage"), ("MLP no lugar da regra", "mlp_head")]]


def half(exp, pipeline, tests):
    """Cells for [CLS] and COVER on one half of the main table; dagger = COVER vs [CLS]."""
    cls, cov = (load(exp, pipeline, v, tests) for v in ("pair_cls", "coverage_pl_v1"))
    out = [[], []]
    for key, _, _ in tests:
        m = [np.mean([s[key] for s in d.values()]) for d in (cls, cov)]
        p = mpt.paired_p(cov, cls, key)
        out[0].append(mpt.cell([s[key] for s in cls.values()], m[0] > m[1], ""))
        out[1].append(mpt.cell([s[key] for s in cov.values()], m[1] > m[0],
                               "$^{\\dagger}$" if p is not None and p < 0.05 else ""))
    return out


def main_large() -> str:
    """CLS vs COVER with the large encoders, English tests left and Portuguese right."""
    groups = [("Monolíngue", "RoBERTa-large (treino SICK)", "Albertina-900M (treino InferBR)",
               half(E11, "sick_en_ablation", EN), half(E14, "inferbr_pt_large_ablation", PT)),
              ("Entre línguas", "XLM-R-large (treino InferBR)", "XLM-R-large (treino SICK)",
               half(E14, "xling_large_pt_to_en_ablation", EN), half(E14, "xling_large_en_to_pt_ablation", PT))]
    lines = [f"\\begin{{tabular}}{{@{{}}l{'c' * len(EN)}{'c' * len(PT)}@{{}}}}", "\\toprule",
             f" & \\multicolumn{{{len(EN)}}}{{c}}{{Testes em inglês}} & \\multicolumn{{{len(PT)}}}{{c}}{{Testes em português}} \\\\",
             f"\\cmidrule(lr){{2-{len(EN) + 1}}}\\cmidrule(l){{{len(EN) + 2}-{len(EN) + len(PT) + 1}}}",
             "Sistema & " + " & ".join(h for _, h, _ in EN + PT) + " \\\\"]
    for title, en, pt, (cen, ccov), (pcls, pcov) in [(g[0], g[1], g[2], g[3], g[4]) for g in groups]:
        lines += ["\\midrule", f"\\textbf{{{title}}} & \\multicolumn{{{len(EN)}}}{{c}}{{\\textit{{{en}}}}} & "
                  f"\\multicolumn{{{len(PT)}}}{{c}}{{\\textit{{{pt}}}}} \\\\",
                  "\\cls{} & " + " & ".join(cen + pcls) + " \\\\",
                  "\\model{} & " + " & ".join(ccov + pcov) + " \\\\"]
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


SYSTEMS = [("K-BERT", "kbert_injection"), ("KGAnet", "kganet_rel_gat"),
           ("KGNLI", "kgnli_dual"), ("\\model{}", "coverage_pl_v1")]


def side(exp, cover_pipe, base_pipes, tests):
    """Cells per system on one side (EN or PT tests); dagger = p<.05 against COVER; S = partial."""
    data = []
    for _, v in SYSTEMS:
        d = {}
        for pipe in ([cover_pipe] if v in ("pair_cls", "coverage_pl_v1") else base_pipes):
            d = d or load(exp, pipe, v, tests)
        data.append(d)
    cov = data[-1]
    if not any(data):  # nothing finished on this side yet
        return [[f"\\multicolumn{{{len(tests)}}}{{c}}{{\\textcolor{{gray}}{{na fila}}}}"] for _ in SYSTEMS]
    cols = [[] for _ in SYSTEMS]
    for key, _, _ in tests:
        means = {i: np.mean([s[key] for s in d.values()]) for i, d in enumerate(data) if d}
        best = max(means, key=means.get) if means else None
        for i, d in enumerate(data):
            if not d:
                cols[i].append("--" if cov else "")
                continue
            mark = ""
            if i < len(SYSTEMS) - 1 and cov:
                p = mpt.paired_p(d, cov, key)
                mark = "$^{\\dagger}$" if p is not None and p < 0.05 else ""
            if len(d) < 10:
                mark += "$^{\\S}$"
            cols[i].append(mpt.cell([s[key] for s in d.values()], best == i, mark))
    return cols


def baselines_grid(groups) -> str:
    """groups: (title, en_label, pt_label, (exp, cover_pipe, base_pipes) for EN, same for PT)."""
    lines = [f"\\begin{{tabular}}{{@{{}}l{'c' * len(EN)}{'c' * len(PT)}@{{}}}}", "\\toprule",
             f" & \\multicolumn{{{len(EN)}}}{{c}}{{Testes em inglês}} & \\multicolumn{{{len(PT)}}}{{c}}{{Testes em português}} \\\\",
             f"\\cmidrule(lr){{2-{len(EN) + 1}}}\\cmidrule(l){{{len(EN) + 2}-{len(EN) + len(PT) + 1}}}",
             "Sistema & " + " & ".join(h for _, h, _ in EN + PT) + " \\\\"]
    for title, en, pt, en_spec, pt_spec in groups:
        ce, cp = side(*en_spec, EN), side(*pt_spec, PT)
        lines += ["\\midrule", f"\\textbf{{{title}}} & \\multicolumn{{{len(EN)}}}{{c}}{{\\textit{{{en}}}}} & "
                  f"\\multicolumn{{{len(PT)}}}{{c}}{{\\textit{{{pt}}}}} \\\\"]
        for i, (label, _) in enumerate(SYSTEMS):
            if i == len(SYSTEMS) - 1:
                lines.append("\\cmidrule(l){1-10}")
            lines.append(f"{label} & " + " & ".join(ce[i] + cp[i]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def roberta_base_variants() -> str:
    return base_variants("sick_en_base", mpt.EN_TESTS, ("sick_en_base_lex_wordnet", "sick_en_base_lex_wiktionary"))


def base_variants(prefix: str, T, lex_pipes) -> str:
    """Base encoder: [CLS] and COVER in MCC (dagger: COVER vs [CLS]), then the paired difference of
    each ablation to COVER (asterisk: Holm over the five ablations, and over the two lexicon sources;
    section sign: fewer than 10 seeds; empty rows: gray status)."""
    E = "experiment_0014/"
    saved, mpt.EXP = mpt.EXP, ROOT / "runs"  # other builders point mpt.EXP at one experiment
    full = mpt.scores([E + prefix], "coverage_pl_v1", T)
    cls = mpt.scores([E + prefix], "pair_cls", T)
    abl = [(v, lab, mpt.scores([E + prefix + "_ablation"], v, T)) for v, lab in mpt.ABL_ROWS]
    lex = [(None, f"$-$ {lab}", mpt.scores([E + pipe], "coverage_pl_v1", T))
           for lab, pipe in zip(mpt.LEX_LABELS, lex_pipes)]
    n = len(T)
    lines = [f"\\begin{{tabular}}{{@{{}}l{'c' * n}@{{}}}}", "\\toprule",
             "Sistema & " + " & ".join(h for _, h, _ in T) + " \\\\", "\\midrule"]
    for label, d, ref in (("\\cls{}", cls, None), ("\\model{}", full, cls)):
        cells = []
        for k, _, _ in T:
            p = mpt.paired_p(d, ref, k) if ref else None
            cells.append(mpt.cell([s[k] for s in d.values()], False, "$^{\\dagger}$" if p is not None and p < 0.05 else ""))
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    lines.append("\\midrule")
    marks = {}
    for fam in (abl, lex):
        for k, _, _ in T:
            raw = {lab: mpt.paired_p(d, full, k) for _, lab, d in fam if d}
            for lab, p in mpt.holm(raw, len(fam)).items():
                if p < 0.05:
                    marks[(lab, k)] = "$^{*}$"
    order = [abl[1], *lex, abl[2], abl[0], abl[3], abl[4]]  # lexicon (+ sources), attention, conflict, coverage, MLP
    for _, lab, d in order:
        if not d:
            lines.append(f"{lab} & \\multicolumn{{{n}}}{{c}}{{\\textcolor{{gray}}{{na fila}}}} \\\\")
            continue
        part = "$^{\\S}$" if len(d) < 10 else ""
        cells = [mpt.delta_cell(d, full, k, marks.get((lab, k), "") + part) for k, _, _ in T]
        lines.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    out = "\n".join(lines) + "\n"
    mpt.EXP = saved
    for a, b in PT_LABELS:
        out = out.replace(a, b)
    return out


PT_LABELS = [("English tests", "Testes em inglês"), ("Portuguese tests", "Testes em português"),
             ("System &", "Sistema &"), ("(full)", "(completo)"), ("$-$ conflict", "$-$ conflito"),
             ("$-$ lexicon", "$-$ léxico"), ("$-$ attention", "$-$ atenção"), ("$-$ coverage", "$-$ cobertura"),
             ("MLP head", "MLP no lugar da regra"), ("{all}", "{todo}"), (" all &", " todo &")]
MONO_LP = ("Monolíngue", "RoBERTa-large (treino SICK)", "Albertina-900M (treino InferBR)")
XL_LP = ("Entre línguas", "XLM-R-large (treino InferBR)", "XLM-R-large (treino SICK)")
MONO_BP = ("Monolíngue", "RoBERTa-base (treino SICK)", "Albertina-100M (treino InferBR)")
XL_BP = ("Entre línguas", "XLM-R-base (treino InferBR)", "XLM-R-base (treino SICK)")


def paper_style(build):
    """Run a make_paper_tables builder with its own settings (10 seeds, runs/ root); Portuguese labels."""
    saved = mpt.EXP, mpt.N_SEEDS
    mpt.EXP, mpt.N_SEEDS = ROOT / "runs", 10
    try:
        tex = build()
    finally:
        mpt.EXP, mpt.N_SEEDS = saved
    for a, b in PT_LABELS:
        tex = tex.replace(a, b)
    tex = tex.replace("\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}l", "\\begin{tabular}{@{}l")
    tex = tex.replace("\\end{tabular*}", "\\end{tabular}")
    n = len(EN) + len(PT)
    empty = " & " + " & ".join([""] * n) + " \\\\"  # a row whose runs have not finished
    tex = "\n".join(l.split(" & ")[0] + f" & \\multicolumn{{{n}}}{{c}}{{\\textcolor{{gray}}{{na fila}}}} \\\\"
                    if " & " in l and all(c.strip() in ("", "\\\\") for c in l.split(" & ")[1:]) else l
                    for l in tex.split("\n"))
    return tex


def cls_vs_cover(base: bool) -> str:
    systems = [mpt.MAIN_SYSTEMS[0], mpt.MAIN_SYSTEMS[-1]]
    rows = mpt.base_rows if base else mpt.rows_for
    mono, xl = (MONO_BP, XL_BP) if base else (MONO_LP, XL_LP)
    return paper_style(lambda: mpt.combined_main([(mono, rows("mono", systems)), (xl, rows("xl", systems))]))


PT_TITLES = {"mono_l": MONO_LP, "xl_l": XL_LP, "mono_b": MONO_BP, "xl_b": XL_BP}


def ablation_part(keep, size="l") -> str:
    """Ablation rows named in keep (variant names and/or lexicon labels), for the large ("l") or base
    ("b") encoders; full model on the first row; Holm families as in the paper."""
    which = (f"mono_{size}", f"xl_{size}")
    return paper_style(lambda: mpt.combined_ablation(
        [g[:5] for g in mpt.ablation_groups(True, keep, which, PT_TITLES)]))



def _hide_partial_pt(tex):
    """Replace the 4 PT cells of partial (§) or not-started (--) rows by a gray status."""
    out = []
    for line in tex.splitlines():
        cells = line.split(" & ")
        if len(cells) == 10 and line.rstrip().endswith("\\\\"):
            pt = " & ".join(cells[6:])
            status = "na fila" if pt.startswith("--") else None
            if status:
                line = " & ".join(cells[:6]) + f" & \\multicolumn{{4}}{{c}}{{\\textcolor{{gray}}{{{status}}}}} \\\\"
        out.append(line)
    return "\n".join(out) + ("\n" if tex.endswith("\n") else "")

def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tables = {
        "lex_en": table([
            ("\\cls{}", E11, "sick_en_ablation", "pair_cls"),
            ("WordNet + Wiktionary (0011)", E11, "sick_en_ablation", "coverage_pl_v1"),
            ("só WordNet", E14, "sick_en_lex_wordnet", "coverage_pl_v1"),
            ("só Wiktionary", E14, "sick_en_lex_wiktionary", "coverage_pl_v1"),
        ], EN, ref=0, midrules=(1, 2)),
        "pt_large": table([
            ("BERTimbau-base \\cls{} (0011)", E11, "inferbr_pt_ablation", "pair_cls"),
            ("BERTimbau-base \\model{} (0011)", E11, "inferbr_pt_ablation", "coverage_pl_v1"),
            ("Albertina-900M \\cls{}", E14, "inferbr_pt_large_ablation", "pair_cls"),
            ("Albertina-900M \\model{}", E14, "inferbr_pt_large_ablation", "coverage_pl_v1"),
        ], PT, ref=2, midrules=(2,)),
        "xl_large_en": table([
            ("XLM-R-base \\cls{} (0011)", E11, "xling_en_to_pt_ablation", "pair_cls"),
            ("XLM-R-base \\model{} (0011)", E11, "xling_en_to_pt_ablation", "coverage_pl_v1"),
            ("XLM-R-large \\cls{}", E14, "xling_large_en_to_pt_ablation", "pair_cls"),
            ("XLM-R-large \\model{}", E14, "xling_large_en_to_pt_ablation", "coverage_pl_v1"),
        ], EN, ref=2, midrules=(2,)),
        "xl_large_pt": table([
            ("XLM-R-base \\cls{} (0011)", E11, "xling_en_to_pt_ablation", "pair_cls"),
            ("XLM-R-base \\model{} (0011)", E11, "xling_en_to_pt_ablation", "coverage_pl_v1"),
            ("XLM-R-large \\cls{}", E14, "xling_large_en_to_pt_ablation", "pair_cls"),
            ("XLM-R-large \\model{}", E14, "xling_large_en_to_pt_ablation", "coverage_pl_v1"),
        ], PT, ref=2, midrules=(2,)),
        "xl_large_pt_to_en": table([
            ("XLM-R-base \\cls{} (0011)", E11, "xling_pt_to_en_ablation", "pair_cls"),
            ("XLM-R-base \\model{} (0011)", E11, "xling_pt_to_en_ablation", "coverage_pl_v1"),
            ("XLM-R-large \\cls{}", E14, "xling_large_pt_to_en_ablation", "pair_cls"),
            ("XLM-R-large \\model{}", E14, "xling_large_pt_to_en_ablation", "coverage_pl_v1"),
        ], EN, ref=2, midrules=(2,)),
        "pt_ablation": table([
            ("\\cls{}", E14, "inferbr_pt_large_ablation", "pair_cls"),
            ("\\model{} (completo)", E14, "inferbr_pt_large_ablation", "coverage_pl_v1"),
        ] + ABL(E14, "inferbr_pt_large_ablation"), PT, ref=1, midrules=(1, 2)),
        "lex_pt": table([
            ("\\cls{}", E14, "inferbr_pt_large_ablation", "pair_cls"),
            ("PT-LKB + Wiktionary", E14, "inferbr_pt_large_ablation", "coverage_pl_v1"),
            ("só PT-LKB", E14, "inferbr_pt_large_lex_ptlkb", "coverage_pl_v1"),
            ("só Wiktionary", E14, "inferbr_pt_large_lex_wiktionary", "coverage_pl_v1"),
        ], PT, ref=0, midrules=(1, 2)),
        "xl_pt_to_en_ablation": table([
            ("\\cls{}", E14, "xling_large_pt_to_en_ablation", "pair_cls"),
            ("\\model{} (completo)", E14, "xling_large_pt_to_en_ablation", "coverage_pl_v1"),
        ] + ABL(E14, "xling_large_pt_to_en_ablation"), EN, ref=1, midrules=(1, 2)),
        "xl_baselines_pt": table([
            ("XLM-R-large \\cls{}", E14, "xling_large_en_to_pt_ablation", "pair_cls"),
            ("K-BERT", E14, "xling_large_en_to_pt_graph_baselines", "kbert_injection"),
            ("KGAnet", E14, "xling_large_en_to_pt_graph_baselines", "kganet_rel_gat"),
            ("KGNLI", E14, "xling_large_en_to_pt_graph_baselines", "kgnli_dual"),
            ("\\model{}", E14, "xling_large_en_to_pt_ablation", "coverage_pl_v1"),
        ], PT, ref=0, midrules=(1, 4)),
        "pt_baselines": table([
            ("Albertina-900M \\cls{}", E14, "inferbr_pt_large_ablation", "pair_cls"),
            ("K-BERT", E14, "inferbr_pt_large_graph_baselines", "kbert_injection"),
            ("KGAnet", E14, "inferbr_pt_large_graph_baselines", "kganet_rel_gat"),
            ("KGNLI", E14, "inferbr_pt_large_graph_baselines", "kgnli_dual"),
            ("\\model{}", E14, "inferbr_pt_large_ablation", "coverage_pl_v1"),
        ], PT, ref=0, midrules=(1, 4)),
        "xl_baselines_en": table([
            ("XLM-R-large \\cls{}", E14, "xling_large_pt_to_en_ablation", "pair_cls"),
            ("K-BERT", E14, "xling_large_pt_to_en_graph_baselines", "kbert_injection"),
            ("KGAnet", E14, "xling_large_pt_to_en_graph_baselines", "kganet_rel_gat"),
            ("KGNLI", E14, "xling_large_pt_to_en_graph_baselines", "kgnli_dual"),
            ("\\model{}", E14, "xling_large_pt_to_en_ablation", "coverage_pl_v1"),
        ], EN, ref=0, midrules=(1, 4)),
    }
    tables["main_large"] = main_large()
    # deck of 09/12: only the results that arrived after 02/12
    global SYSTEMS
    saved, SYSTEMS = SYSTEMS, [("KGNLI", "kgnli_dual"), ("\\model{}", "coverage_pl_v1")]
    tables["new_kgnli"] = baselines_grid([
        ("KGNLI", "XLM-R-large, treino InferBR (PT$\\to$EN)", "Albertina-900M, treino InferBR",
         (E14, "xling_large_pt_to_en_ablation", ["xling_large_pt_to_en_graph_baselines"]),
         (E14, "inferbr_pt_large_ablation", ["inferbr_pt_large_graph_baselines"]))])
    SYSTEMS = saved
    saved_min, mpt.MIN_SEEDS = mpt.MIN_SEEDS, 10  # deck: hide halves that are still partial
    tables["new_lex_xl"] = paper_style(lambda: mpt.combined_ablation(
        [g[:5] for g in mpt.ablation_groups(True, {"Wiktionary", "WordNet / PT-LKB"}, ("xl_l", "xl_b"), PT_TITLES)]))
    mpt.MIN_SEEDS = saved_min
    tables["new_lex_xl"] = tables["new_lex_xl"].replace(
        " &  &  &  &  &  & ", " & \\multicolumn{5}{c}{\\textcolor{gray}{rodando}} & ")
    tables["new_roberta_base"] = roberta_base_variants()
    tables["new_albertina_base"] = base_variants("inferbr_pt_base", mpt.PT_TESTS,
                                                 ("inferbr_pt_base_lex_ptlkb", "inferbr_pt_base_lex_wiktionary")
                                                 ).replace("WordNet / PT-LKB", "PT-LKB")
    tables["cls_large"] = cls_vs_cover(False)
    tables["cls_base"] = cls_vs_cover(True)
    tables["abl_graph_lex"] = ablation_part({"coverage_pl_v1_no_graph", "coverage_pl_v1_no_symbolic"})
    tables["abl_lexicons"] = ablation_part({"Wiktionary", "WordNet / PT-LKB"})
    tables["abl_base_graph_lex"] = ablation_part({"coverage_pl_v1_no_graph", "coverage_pl_v1_no_symbolic"}, "b")
    tables["abl_base_lexicons"] = ablation_part({"Wiktionary", "WordNet / PT-LKB"}, "b")
    tables["abl_base_rule"] = ablation_part({"coverage_pl_v1_no_conflict", "coverage_pl_v1_no_coverage",
                                             "coverage_pl_v1_mlp_head"}, "b")
    tables["abl_rule"] = ablation_part({"coverage_pl_v1_no_conflict", "coverage_pl_v1_no_coverage",
                                        "coverage_pl_v1_mlp_head"})
    tables["baselines_large"] = baselines_grid([
        ("Monolíngue", "RoBERTa-large (treino SICK)", "Albertina-900M (treino InferBR)",
         (E11, "sick_en_ablation", ["sick_en_graph_baselines", "sick_en_kbert"]),
         (E14, "inferbr_pt_large_ablation", ["inferbr_pt_large_graph_baselines"])),
        ("Entre línguas", "XLM-R-large (treino InferBR)", "XLM-R-large (treino SICK)",
         (E14, "xling_large_pt_to_en_ablation", ["xling_large_pt_to_en_graph_baselines"]),
         (E14, "xling_large_en_to_pt_ablation", ["xling_large_en_to_pt_graph_baselines"]))])
    tables["baselines_base"] = baselines_grid([
        ("Monolíngue", "RoBERTa-base (treino SICK)", "Albertina-100M (treino InferBR)",
         (E14, "sick_en_base", ["sick_en_base_graph_baselines", "sick_en_base_kbert"]),
         (E14, "inferbr_pt_base", ["inferbr_pt_base_graph_baselines"])),
        ("Entre línguas", "XLM-R-base (treino InferBR)", "XLM-R-base (treino SICK)",
         (E11, "xling_pt_to_en_ablation", ["xling_pt_to_en_graph_baselines"]),
         (E11, "xling_en_to_pt_ablation", ["xling_en_to_pt_graph_baselines"]))])
    # deck of 09/12: RoBERTa-base baselines (new since 02/12); Albertina-100M is running on machine A
    tables["new_baselines_rb"] = baselines_grid([
        ("", "RoBERTa-base (treino SICK)", "Albertina-100M (treino InferBR)",
         (E14, "sick_en_base", ["sick_en_base_graph_baselines", "sick_en_base_kbert"]),
         (E14, "inferbr_pt_base", ["inferbr_pt_base_graph_baselines"]))]).replace("{na fila}", "{rodando}")
    tables["new_baselines_rb"] = _hide_partial_pt(tables["new_baselines_rb"])
    for name, tex in tables.items():
        (OUT / f"{name}.tex").write_text(tex, encoding="utf-8")
        print(OUT / f"{name}.tex")


if __name__ == "__main__":
    main()
