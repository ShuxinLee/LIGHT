# Equation Editability Environment Check

```text
MathType_COM=not available: Retrieving the COM class factory for component with CLSID {00000000-0000-0000-0000-000000000000} failed due to the following error: 80040154 Class not registered (Exception from HRESULT: 0x80040154 (REGDB_E_CLASSNOTREG)).
Word_COM=available

```

## Decision

MathType COM is not assumed. The Word v2 manuscript uses Word-native OMML equation zones generated from LaTeX-like source strings. These equations are editable in Word's equation environment, while the LaTeX source is preserved in `paper_behavior_state_signal_control/equations/equations_latex_source.tex`.
