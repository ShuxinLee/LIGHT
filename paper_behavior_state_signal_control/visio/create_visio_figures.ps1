$ErrorActionPreference = 'Stop'
$figures = @(
@{Name='fig1_background_scenario'; Title='Background scenario of behavior heterogeneity in signal control'; SvgName='fig1_background_scenario.svg'; VsdxName='fig1_background_scenario.vsdx'}
@{Name='fig2_research_framework'; Title='Overall research framework'; SvgName='fig2_research_framework.svg'; VsdxName='fig2_research_framework.vsdx'}
@{Name='fig3_behavior_state_construction'; Title='Construction of driving behavior states'; SvgName='fig3_behavior_state_construction.svg'; VsdxName='fig3_behavior_state_construction.vsdx'}
@{Name='fig4_behavior_state_aware_ppo_mechanism'; Title='Behavior-state-aware PPO/IPPO signal-control mechanism'; SvgName='fig4_behavior_state_aware_ppo_mechanism.svg'; VsdxName='fig4_behavior_state_aware_ppo_mechanism.vsdx'}
@{Name='fig5_changsha4x4_experiment_scenario'; Title='Changsha 4x4 experimental network and simulation scenario'; SvgName='fig5_changsha4x4_experiment_scenario.svg'; VsdxName='fig5_changsha4x4_experiment_scenario.vsdx'}
)
$visio = New-Object -ComObject Visio.Application
$visio.Visible = $false
foreach ($fig in $figures) {
  $svgPath = Join-Path $PSScriptRoot $fig.SvgName
  $vsdxPath = Join-Path $PSScriptRoot $fig.VsdxName
  $doc = $visio.Documents.Add("")
  $page = $visio.ActivePage
  $page.PageSheet.CellsU("PageWidth").FormulaU = "16 in"
  $page.PageSheet.CellsU("PageHeight").FormulaU = "9 in"
  $title = $page.DrawRectangle(1, 8.15, 15, 8.75)
  $title.Text = $fig.Title
  $title.CellsU("LinePattern").FormulaU = "0"
  $title.CellsU("FillPattern").FormulaU = "0"
  $title.CellsU("Char.Size").FormulaU = "18 pt"
  $img = $page.Import($svgPath)
  $img.CellsU("PinX").FormulaU = "8 in"
  $img.CellsU("PinY").FormulaU = "4.35 in"
  $img.CellsU("Width").FormulaU = "14.8 in"
  $img.CellsU("Height").FormulaU = "8.1 in"
  $doc.SaveAs($vsdxPath)
  $doc.Close()
}
$visio.Quit()
