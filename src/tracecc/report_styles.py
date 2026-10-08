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
.target > summary { display: flex; align-items: center; gap: 12px; padding: 14px 18px;
  cursor: pointer; }
.target > summary h2 { margin: 0; font-size: 25px; }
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
.timelineSenseInventory { margin: 14px 16px 18px; }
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
.timelineSensePlot img { display: block; width: 100%; border: 1px solid var(--line);
  border-radius: 6px; background: white; }
.plotCaption { margin: 6px 2px 0; color: var(--muted); font-size: 12px; }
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
.timelineSenseClusters { display: grid; grid-template-columns: 1fr;
  gap: 12px; align-items: start; margin-top: 12px; }
.timelineSenseCluster { display: grid; gap: 8px; padding: 12px;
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
