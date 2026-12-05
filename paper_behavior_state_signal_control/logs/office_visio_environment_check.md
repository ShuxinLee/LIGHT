# Office / Visio Environment Check

| Capability | Status | Detail |
| --- | --- | --- |
| python-docx | Available | Used for deterministic DOCX creation |
| Word style/template | Available | Generated directly with Word styles; no external template used |
| LibreOffice render | Unavailable | not found |
| Windows PowerShell | Available | Used for Office COM probing |
| Microsoft Word COM | Available | 16.0 |
| Microsoft Visio COM | Available | 16.0 |
| EndNote registry | Available | HKCU key found |
| Codex in WSL | No | Current script runs from Windows PowerShell path |

## Generation implications

- Automatic `.docx` generation: yes.
- Automatic `.vsdx` generation: Visio COM is available, but automatic execution is kept in safe mode unless RUN_VISIO_COM=1 is set.
- Automatic high-resolution figure export: SVG/PNG fallback is generated; Visio export can be retried manually from the generated PowerShell script.
- EndNote: this stage keeps searchable `[CITATION_NEEDED: ...]` placeholders and does not create fake EndNote fields.

## Fallback if Visio COM is not usable

Use the generated SVG files in `paper_behavior_state_signal_control/visio/` and open them in Visio. Then save each file as `.vsdx` and export 300 dpi PNG/PDF manually.
