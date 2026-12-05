# Research Preparation and Development Rules
Scope: BH_MTCRL_TRC, ordinary passenger HDVs of calm/neutral/aggressive style and AVs; exclude emergency vehicles and preemption.
Start at BH_MTCRL_TRC/PROJECT_INDEX.md, RESEARCH_CONTEXT.md, NEXT_TASK.md and KNOWN_ISSUES.md.
Do not overwrite historical results, checkpoints, demand, failed runs or user changes. Use distinct run IDs and explicit output folders.
Do not infer effectiveness from method names/manuscripts. Read actual results, maintain paired seeds, identical demand/horizons and completion metrics.
Keep raw GPS, DBNet data, unlicensed derived statistics, unpublished manuscripts, archives and model weights local unless sharing permission is established. Never commit credentials or git-add the whole tree.
Preparation permits environment/entry fixes and bounded smoke only. Formal training, algorithm revisions and paper drafting are subsequent tasks.
Clearly distinguish measured fuel, trajectory estimates, SUMO estimates, literature assumptions and uncalibrated placeholders. Never invent reaction times, headways or leader/follower relations from isolated GPS data.
Use environment variables SUMO_HOME, SUMO_BINARY, TRC_DATA_ROOT. Set PYTHONHASHSEED before starting Python. Linux status must be reported as untested until tested.
Performance gate precedes formal writing. Preserve main; use research branches; never force push or change visibility without explicit instruction.
