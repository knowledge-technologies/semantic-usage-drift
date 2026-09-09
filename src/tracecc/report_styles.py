"""CSS shared by TRACE sense reports."""

REPORT_CSS = """
:root { color-scheme: light; --ink: #202124; --muted: #5f6368; --line: #d8dee4;
  --panel: #fff; --page: #f6f8fa; --accent: #0b7285; --accent-strong: #084c61;
  --baseline: #9a3412; --baseline-soft: #ffedd5; --current: #2563eb;
  --current-soft: #dbeafe; }
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink); font-family: Inter,
  ui-sans-serif, system-ui, sans-serif; line-height: 1.45; }
.page { width: min(1180px, calc(100% - 48px)); margin: auto; padding: 40px 0 64px; }
.hero { margin-bottom: 28px; border-bottom: 1px solid var(--line); padding-bottom: 22px; }
h1 { margin: 0 0 8px; font-size: 38px; } .hero p { margin: 0; color: var(--muted); }
.legend { margin: 0 0 28px; padding: 16px 18px; background: var(--panel);
  border: 1px solid var(--line); border-radius: 8px; }
.target { margin: 0 0 18px; background: var(--panel); border: 1px solid var(--line);
  border-radius: 8px; }
.target > summary { display: flex; align-items: center; gap: 12px; padding: 14px 18px;
  cursor: pointer; }
.target > summary h2 { margin: 0; font-size: 25px; }
.targetSummaryMeta { margin-left: auto; color: var(--muted); font-size: 12px; }
.timelineSenseInventory { margin: 14px 16px 18px; }
.timelineSensePlot img { display: block; width: 100%; border: 1px solid var(--line);
  border-radius: 6px; background: white; }
.timelineSenseClusters, .inventoryPairs { display: grid; gap: 12px; margin-top: 12px; }
.timelineSenseCluster, .inventoryCommunity { display: grid; gap: 8px; padding: 12px;
  border: 1px solid var(--line); border-radius: 6px; background: white; }
.inventoryPair { display: grid; grid-template-columns: minmax(0,1fr) 96px minmax(0,1fr);
  gap: 12px; }
.inventoryRelation { display: grid; align-content: center; justify-items: center;
  color: var(--muted); }
.inventoryBar { overflow: hidden; height: 10px; border-radius: 999px;
  background: var(--baseline-soft); }
.inventoryBar span { display: block; height: 100%; background: var(--baseline); }
.inventoryBarCurrent { background: var(--current-soft); }
.inventoryBarCurrent span { background: var(--current); }
.inventoryExamples { margin: 0; padding-left: 18px; font-size: 12px; }
.inventoryCommunityEmpty, .inventoryEmpty { display: none; }
@media (max-width: 780px) { .page { width: min(100% - 28px,1180px); }
  .inventoryPair { grid-template-columns: 1fr; } }
"""
