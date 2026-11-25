"""CSS shared by TRACE sense reports."""

REPORT_CSS = """
:root { color-scheme: light; --ink: #202124; --muted: #5f6368; --line: #d8dee4;
  --panel: #fff; --page: #f6f8fa; --accent: #0b7285; --accent-strong: #084c61;
  --baseline: #9a3412; --baseline-soft: #ffedd5; --current: #2563eb;
  --current-soft: #dbeafe; --ok: #166534; --ok-soft: #dcfce7; }
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink); font-family: Inter,
  ui-sans-serif, system-ui, sans-serif; line-height: 1.45; }
.page { width: min(1180px, calc(100% - 48px)); margin: auto; padding: 40px 0 64px; }
.hero { margin-bottom: 28px; border-bottom: 1px solid var(--line); padding-bottom: 22px; }
h1 { margin: 0 0 8px; font-size: 38px; } .hero p { margin: 0; color: var(--muted); }
.heroMeta { margin: 6px 0 0; font-size: 13px; }
.legend { margin: 0 0 28px; padding: 16px 18px; background: var(--panel);
  border: 1px solid var(--line); border-radius: 8px; }
.reportWarning { margin: 0 0 16px; padding: 14px 18px; background: var(--baseline-soft);
  border: 2px solid var(--baseline); border-radius: 8px; color: var(--baseline);
  font-weight: 600; }
.overview { margin: 0 0 28px; padding: 6px 18px; background: var(--panel);
  border: 1px solid var(--line); border-radius: 8px; }
.overview table { width: 100%; border-collapse: collapse; font-size: 14px; }
.overview th { padding: 12px 10px 8px; border-bottom: 1px solid var(--line);
  text-align: left; color: var(--muted); font-size: 11px; font-weight: 600;
  letter-spacing: 0.05em; text-transform: uppercase; }
.overview td { padding: 8px 10px; border-bottom: 1px solid var(--line); }
.overview tbody tr:last-child td { border-bottom: 0; }
.overview tbody tr:hover { background: var(--page); }
.overview a { color: var(--accent-strong); font-weight: 600; text-decoration: none; }
.overview a:hover { text-decoration: underline; }
.overviewRank { width: 2em; color: var(--muted); font-variant-numeric: tabular-nums; }
.overviewScoreCell { min-width: 230px; white-space: nowrap; }
.overviewBar { display: inline-block; vertical-align: middle; width: 140px; height: 8px;
  overflow: hidden; border-radius: 999px; background: var(--current-soft); }
.overviewBar span { display: block; height: 100%; background: var(--current); }
.overviewScoreValue { margin-left: 8px; color: var(--muted); font-size: 12px;
  font-variant-numeric: tabular-nums; }
.overviewOccurrences { color: var(--muted); font-variant-numeric: tabular-nums; }
.target { margin: 0 0 18px; background: var(--panel); border: 1px solid var(--line);
  border-radius: 8px; scroll-margin-top: 16px; }
.targetHeader { display: flex; align-items: center; gap: 12px; padding: 14px 18px; }
.targetHeader h2 { margin: 0; font-size: 25px; }
.tabs { position: sticky; top: 0; z-index: 5; display: flex; gap: 4px; margin: 0 0 20px;
  padding: 8px 0; overflow-x: auto; background: var(--page);
  border-bottom: 1px solid var(--line); }
.tabs a { flex: none; padding: 6px 12px; border-radius: 6px; color: var(--accent-strong);
  font-size: 13px; font-weight: 600; text-decoration: none; white-space: nowrap; }
.tabs a:hover { background: var(--panel); }
.tabs a.tabActive { background: var(--accent-strong); color: white; }
.tab[hidden] { display: none; }
.tab { scroll-margin-top: 64px; }
.ruleList { margin: 0 18px 12px; }
.ruleList > summary { cursor: pointer; color: var(--accent-strong); font-weight: 600; }
.ruleList code { font-size: 13px; word-break: break-all; }
.ruleComment { color: var(--muted); font-size: 12px; }
.ruleDeny code { color: var(--baseline); }
.ruleWhere, .ruleCount { color: var(--muted); font-size: 12px; white-space: nowrap;
  font-variant-numeric: tabular-nums; }
.targetRank { display: grid; flex: none; place-items: center; width: 30px; height: 30px;
  border: 1px solid var(--line); border-radius: 8px; background: var(--page);
  color: var(--accent-strong); font-size: 14px; font-weight: 700; }
.targetSummaryMeta { margin-left: auto; display: flex; align-items: center; gap: 8px;
  color: var(--muted); font-size: 12px; }
.targetOccurrences { font-variant-numeric: tabular-nums; }
.pill { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 11px;
  font-weight: 600; white-space: nowrap; }
.pillScore { background: var(--current-soft); color: var(--accent-strong); }
.pillEligible { background: var(--ok-soft); color: var(--ok); }
.pillIneligible { background: var(--baseline-soft); color: var(--baseline); }
.binnedSenseInventory { margin: 14px 16px 18px; }
.inventorySampling { margin: 0; color: var(--muted); font-size: 13px; }
.chipGrid { display: flex; flex-wrap: wrap; gap: 8px; margin: 12px 0 0; }
.chip { display: grid; gap: 2px; padding: 7px 12px; border: 1px solid var(--line);
  border-radius: 8px; background: white; }
.chipLabel { color: var(--muted); font-size: 10px; font-weight: 600;
  letter-spacing: 0.05em; text-transform: uppercase; }
.chipValue { font-size: 15px; font-weight: 600; font-variant-numeric: tabular-nums; }
.inventoryStatus { margin: 10px 0 0; font-size: 12px; }
.inventoryStatusOk { color: var(--ok); }
.inventoryStatusWarn { color: var(--baseline); }
.plotCaption { margin: 6px 2px 0; color: var(--muted); font-size: 12px; }
.senseHidden { display: none !important; }
.senseMix, .senseTrend, .senseComparison,
.wordMix, .frequencyChart, .driftTrend, .driftPaths { position: relative; }
.comparisonGrid line { stroke: var(--line); }
.changePoints { margin: 14px 0; }
.changePoints p, .changePoints ul { margin: 6px 0; font-size: 14px; }
.changeTable { width: 100%; border-collapse: collapse; font-size: 14px; }
.changeTable th, .changeTable td { padding: 4px 8px; border-bottom: 1px solid var(--line);
  text-align: left; vertical-align: top; }
.chartBreak { stroke: #111827; stroke-width: 1.2; stroke-dasharray: 4 3; }
.chartEvent { fill: #111827; }
.chartEpisode { fill: #111827; fill-opacity: 0.07; }
.conceptWords { margin: 2px 0 8px; padding: 0; list-style: none; font-size: 13px; }
.conceptWords li { margin: 0 0 4px; }
.conceptWords li > div { padding-left: 18px; }
.methodLink { margin-left: 4px; color: var(--accent-strong); font-size: 12px;
  font-weight: 600; text-decoration: none; white-space: nowrap; }
.methodLink:hover { text-decoration: underline; }
.methods h3 { margin: 18px 0 4px; font-size: 16px; scroll-margin-top: 64px; }
.methods p { margin: 0 0 8px; font-size: 14px; }
.datasetCount { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.datasetNote { color: var(--muted); font-size: 13px; }
.settingsTable { width: 100%; border-collapse: collapse; font-size: 14px; }
.settingsTable th { width: 12em; padding: 6px 12px 6px 0; text-align: left;
  vertical-align: top; font-weight: 600; }
.settingsTable td { padding: 6px 0; border-top: 1px solid var(--line); }
.settingsTable th { border-top: 1px solid var(--line); }
.settingsTable ul { margin: 0; padding-left: 18px; }
.settingsTable thead th { border-top: 0; color: var(--muted); font-size: 12px;
  text-transform: uppercase; letter-spacing: 0.04em; }
.settingOptions { width: 34%; padding-left: 14px !important; color: var(--muted);
  font-size: 12px; }
.settingExamples { margin: 2px 0 4px; font-size: 12px; color: var(--muted); }
.eventList { margin: 2px 0 10px; padding-left: 20px; font-size: 13px; }
.eventList li { margin: 1px 0; }
.chartEpisodeBar { fill: none; stroke: #111827; stroke-width: 1.6; }
.chartBand { fill-opacity: 0.08; }
.geometryLabel { font-size: 11px; font-weight: 600; }
.chartSvg { display: block; width: 100%; height: auto; border: 1px solid var(--line);
  border-radius: 6px; background: white; font-size: 12px; }
.chartSvg .tick text { font-size: 11px; }
.chartTitle { font-size: 14px; font-weight: 600; }
.chartLabel { fill: var(--muted); font-size: 12px; }
.chartLegend { font-size: 12px; font-weight: 600; }
.chartGroup { display: block; margin: 0 0 4px; font-size: 13px; color: var(--muted); }
g.chartCount { color: #555; }
text.chartCount, .chartCount text { fill: #555; }
.chartCountLine { fill: none; stroke: #555; stroke-width: 1.2; stroke-dasharray: 5 3; }
.chartRule { stroke: #111; stroke-width: 1; stroke-opacity: 0.5; }
.chartHover { fill: transparent; }
.chartSelectable { cursor: col-resize; }
.chartSelection { fill: #2563eb; fill-opacity: 0.12; stroke: #2563eb; stroke-opacity: 0.5;
  pointer-events: none; }
.exportButton { float: right; margin: 4px 0; padding: 5px 14px; font: inherit; font-size: 13px;
  font-weight: 600; border: 1px solid #2563eb; border-radius: 6px; background: #2563eb;
  color: #fff; cursor: pointer; }
.exportButton:hover { background: #1d4ed8; }
.usageExport { float: none; margin: 0 0 0 auto; padding: 2px 10px; font-size: 12px; }
.exportDialog { max-width: 640px; width: calc(100% - 32px); border: 1px solid #cbd5e1;
  border-radius: 10px; padding: 18px 22px; font-size: 14px; }
.exportDialog::backdrop { background: rgb(15 23 42 / 0.35); }
.exportDialog h3 { margin: 0 0 6px; }
.exportNote, .exportStatus { color: #475569; margin: 4px 0 10px; }
.exportRange { display: flex; flex-wrap: wrap; gap: 12px; margin: 8px 0; }
.exportChoices:disabled { opacity: 0.45; }
.exportChoices { border: 1px solid #e2e8f0; border-radius: 6px; margin: 8px 0;
  display: flex; flex-wrap: wrap; gap: 4px 14px; }
.exportField { display: block; margin: 6px 0; }
.exportField input { width: 60%; }
.exportButtons { display: flex; justify-content: flex-end; gap: 8px; }
.exportButtons button { font: inherit; padding: 5px 14px; border-radius: 6px;
  border: 1px solid #cbd5e1; background: #fff; cursor: pointer; }
.exportButtons .exportSubmit { background: #2563eb; border-color: #2563eb; color: #fff; }
.chartTooltip { position: absolute; top: 34px; z-index: 3; min-width: 150px; padding: 8px 10px;
  border: 1px solid var(--line); border-radius: 6px; background: rgba(255, 255, 255, 0.96);
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.12); font-size: 12px; line-height: 1.5;
  pointer-events: none; }
.chartN { color: var(--muted); font-variant-numeric: tabular-nums; }
.agreement { display: inline-block; margin-left: 4px; padding: 0 5px; border-radius: 8px;
  font-size: 11px; font-variant-numeric: tabular-nums; white-space: nowrap; }
.agreement.robust { background: var(--ok-soft); color: var(--ok); }
.agreement.likely { background: var(--current-soft); color: var(--current); }
.agreement.borderline { background: var(--baseline-soft); color: var(--baseline); }
.agreement.single { background: var(--page); color: var(--muted); }
.senseToggles { position: sticky; top: 0; z-index: 2; display: flex; flex-wrap: wrap;
  align-items: center; gap: 6px 14px; margin: 12px 0; padding: 8px 12px;
  border: 1px solid var(--line); border-radius: 6px; background: white;
  font-size: 13px; }
.senseTogglesLabel { color: var(--muted); font-size: 11px; font-weight: 600;
  letter-spacing: 0.05em; text-transform: uppercase; }
.senseToggle { display: inline-flex; align-items: center; gap: 4px; cursor: pointer; }
.senseToggle .communityDot { margin-right: 0; }
.senseToggleShare { color: var(--muted); font-size: 11px; font-variant-numeric: tabular-nums; }
.senseToggles button { padding: 2px 8px; border: 1px solid var(--line); border-radius: 4px;
  background: white; font: inherit; font-size: 12px; cursor: pointer; }
.geometryExamples { margin: 14px 0 18px; }
.geometryExamples h5 { margin: 0 0 4px; font-size: 14px; }
.geometryExamplesGrid { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
  gap: 10px; margin-top: 10px; }
.geometryExampleCard { display: grid; align-content: start; gap: 8px; padding: 12px;
  border: 1px solid var(--line); border-radius: 6px; background: white; }
.geometryExampleCard strong { font-size: 14px; }
.geometryEndpoint { padding-top: 6px; border-top: 1px solid var(--line); }
.geometryEndpointTitle { color: var(--muted); font-size: 12px; font-weight: 600; }
.geometryEndpoint p { margin: 5px 0 0; font-size: 13px; line-height: 1.5; }
.geometryEndpoint .exampleTerm { padding: 0 2px; border-radius: 3px;
  background: var(--current-soft); color: var(--accent-strong); }
.binnedSenseClusters { display: grid; grid-template-columns: 1fr;
  gap: 12px; align-items: start; margin-top: 12px; }
.binnedSenseCluster { display: grid; gap: 8px; padding: 12px;
  border: 1px solid var(--line); border-radius: 6px; background: white; }
.inventoryCommunityHeader { display: flex; align-items: center; gap: 10px; }
.inventoryCommunityLabel { font-size: 15px; }
.communityDot { display: inline-block; width: 10px; height: 10px; margin-right: 6px;
  border-radius: 999px; }
.inventoryCommunitySize { color: var(--muted); font-size: 12px; }
.inventoryShare { margin-left: auto; color: var(--muted); font-size: 12px;
  font-variant-numeric: tabular-nums; }
.inventoryBar { overflow: hidden; height: 10px; border-radius: 999px;
  background: var(--baseline-soft); }
.inventoryBar span { display: block; height: 100%; background: var(--baseline); }
.inventoryBarCurrent { background: var(--current-soft); }
.inventoryBarCurrent span { background: var(--current); }
.inventoryWords { font-size: 13px; } .inventoryWords p { margin: 2px 0; }
.inventoryExamples { display: grid; gap: 3px; margin: 0; padding: 0; list-style: none;
  font-size: 12px; }
.inventoryExamples li { padding: 3px 8px; border-radius: 6px; background: var(--page); }
.exampleTimestamp { display: inline-block; min-width: 76px; margin-right: 6px;
  padding: 1px 6px; border: 1px solid var(--line); border-radius: 5px; background: white;
  color: var(--muted); font-size: 11px; text-align: center;
  font-variant-numeric: tabular-nums; }
.inventoryExamples strong { padding: 0 2px; border-radius: 3px;
  background: var(--current-soft); }
.inventoryMoreExamples summary { margin-top: 4px; color: var(--accent-strong);
  cursor: pointer; font-size: 12px; font-weight: 600; }
.inventoryMoreExamples ul { margin-top: 4px; }
.inventoryEmpty { margin: 0; color: var(--muted); }
@media (max-width: 780px) { .page { width: min(100% - 28px,1180px); }
  .overviewScoreCell { min-width: 0; } }
"""

