// TRACE sense report: draws each concept's charts with d3 (inlined before this
// script) from the data embedded in the page, and shows or hides senses.
//
// A section can also hold the concept's frequency (.frequencyChart), its
// word mix (.wordMix) and its context-drift axes (.driftTrend, drawn as the
// share of the "+ end" like a sense), which the sense checkboxes do not affect.
//
// Every concept section (.senseInventory) holds its sense-mix data in
// .senseMix[data-sense-mix]: bin labels, senses (label, color) and counts per
// bin and sense. The sense checkboxes hide elements tagged data-sense and
// redraw the charts: hidden senses leave the stack, and the remaining shares
// are rescaled to the senses shown. Charts are built when a section first
// comes near the viewport, so a long report opens quickly.
//
// With a report comparison, the data also holds the same counts per compared
// group: the sense mix can show one group, and a comparison chart sets the
// groups' sense shares side by side.
(() => {
  const percent = d3.format(".1%");
  const width = 1100;
  // Compared groups: listed values first, "All others" grey.
  const groupColors = ["#111827", "#c2410c", "#2563eb", "#7c3aed", "#0f766e"];
  const groupColor = (data, g) => data.groups[g] === data.otherGroup
    ? "#6b7280" : groupColors[g % groupColors.length];

  const visibleSenses = (section) => new Set(
    [...section.querySelectorAll("input[data-sense-toggle]")]
      .filter((box) => box.checked).map((box) => box.value));

  // The bin axis shared by every chart of a concept: one band per category,
  // or evenly spaced bins in axis order, labeled about a dozen times.
  const binScale = (data, margin) => {
    const bins = d3.range(data.bins.length);
    const x = data.categorical
      ? d3.scaleBand(bins, [margin.left, width - margin.right]).padding(0.2)
      : d3.scaleLinear([-0.5, bins.length - 0.5], [margin.left, width - margin.right]);
    const center = (i) => data.categorical ? x(i) + x.bandwidth() / 2 : x(i);
    const index = (px) => data.categorical
      ? Math.floor((px - x.range()[0]) / x.step())
      : Math.round(x.invert(px));
    return {bins, x, center, index};
  };

  const drawBinAxis = (svg, data, scale, height, margin) => {
    const step = data.categorical ? 1 : Math.max(1, Math.floor(scale.bins.length / 12));
    svg.append("g").attr("transform", `translate(0,${height - margin.bottom})`)
      .call(d3.axisBottom(scale.x).tickValues(scale.bins.filter((i) => i % step === 0))
        .tickFormat((i) => data.bins[i]))
      .selectAll("text").attr("transform", "rotate(-30)").attr("text-anchor", "end")
      .attr("dx", "-0.4em").attr("dy", "0.5em");
  };

  const sideLabel = (svg, text, x, height, margin, angle, className = "chartLabel") =>
    svg.append("text").attr("class", className).attr("text-anchor", "middle")
      .attr("transform",
        `translate(${x},${(margin.top + height - margin.bottom) / 2}) rotate(${angle})`)
      .text(text);

  const sequence = (data) => data.categorical ? "by category"
    : data.xTitle.startsWith("Position") ? "in corpus order" : "in chronological order";

  // A vertical rule and a readout box that follow the pointer from bin to bin.
  // With ``select``, dragging across the plot selects a range of bins, which
  // ``select(first, last)`` receives.
  const hover = (svg, container, scale, height, margin, describe, select = null) => {
    const rule = svg.append("line").attr("class", "chartRule")
      .attr("y1", margin.top).attr("y2", height - margin.bottom).style("display", "none");
    const band = svg.append("rect").attr("class", "chartSelection").attr("y", margin.top)
      .attr("height", height - margin.top - margin.bottom).style("display", "none");
    const tooltip = document.createElement("div");
    tooltip.className = "chartTooltip";
    tooltip.hidden = true;
    container.append(tooltip);
    const clamp = (i) => Math.max(0, Math.min(scale.bins.length - 1, i));
    const span = (a, b) => {
      const [first, last] = a < b ? [a, b] : [b, a];
      const half = (scale.center(1) - scale.center(0)) / 2 || 0;
      const left = scale.x.bandwidth ? scale.x(first) : scale.center(first) - half;
      const right = scale.x.bandwidth ? scale.x(last) + scale.x.bandwidth()
        : scale.center(last) + half;
      band.attr("x", left).attr("width", right - left).style("display", null);
      return [first, last];
    };
    let start = null;
    let startPx = 0;
    svg.append("rect").attr("class", select ? "chartHover chartSelectable" : "chartHover")
      .attr("x", margin.left).attr("y", margin.top)
      .attr("width", width - margin.left - margin.right)
      .attr("height", height - margin.top - margin.bottom)
      .on("pointerleave", () => { rule.style("display", "none"); tooltip.hidden = true; })
      .on("pointerdown", (event) => {
        if (!select || event.button !== 0) return;
        startPx = d3.pointer(event, svg.node())[0];
        start = clamp(scale.index(startPx));
        event.currentTarget.setPointerCapture(event.pointerId);
      })
      .on("pointerup", (event) => {
        if (start === null) return;
        const px = d3.pointer(event, svg.node())[0];
        const range = span(start, clamp(scale.index(px)));
        start = null;
        // A click is not a selection; a drag of a few pixels is.
        if (Math.abs(px - startPx) / svg.node().getBoundingClientRect().width * width < 6) {
          band.style("display", "none");
          return;
        }
        select(...range, () => band.style("display", "none"));
      })
      .on("pointermove", (event) => {
        const [px] = d3.pointer(event, svg.node());
        if (start !== null) span(start, clamp(scale.index(px)));
        const i = scale.index(px);
        if (i < 0 || i >= scale.bins.length) return;
        rule.attr("x1", scale.center(i)).attr("x2", scale.center(i)).style("display", null);
        tooltip.innerHTML = describe(i);
        tooltip.hidden = false;
        const box = container.getBoundingClientRect();
        const left = scale.center(i) / width * box.width;
        tooltip.style.left = `${left + 12}px`;
        tooltip.style.transform = left > box.width * 0.7 ? "translateX(calc(-100% - 24px))" : "";
      });
  };

  // Change points: a dashed line where a new period starts, a marker over
  // each event bin, and a shaded band over each episode. The hover readout
  // names them.
  const drawChanges = (svg, data, scale, height, margin) => {
    if (data.categorical) return;
    const layer = svg.append("g").attr("pointer-events", "none");
    layer.selectAll("rect").data(data.episodes || []).join("rect").attr("class", "chartEpisode")
      .attr("x", ([first]) => scale.x(first - 0.5))
      .attr("width", ([first, last]) => scale.x(last + 0.5) - scale.x(first - 0.5))
      .attr("y", margin.top).attr("height", height - margin.top - margin.bottom);
    // A bracket over the plot, since the band is faint on stacked charts.
    layer.selectAll("path.chartEpisodeBar").data(data.episodes || []).join("path")
      .attr("class", "chartEpisodeBar").attr("d", ([first, last]) => {
        const [x0, x1, y] = [scale.x(first - 0.5) + 1, scale.x(last + 0.5) - 1, margin.top - 4];
        return `M${x0},${y + 4}V${y}H${x1}V${y + 4}`;
      });
    layer.selectAll("line").data(data.breakpoints).join("line").attr("class", "chartBreak")
      .attr("x1", (i) => scale.x(i - 0.5)).attr("x2", (i) => scale.x(i - 0.5))
      .attr("y1", margin.top).attr("y2", height - margin.bottom);
    layer.selectAll("path.chartEvent").data(data.events).join("path").attr("class", "chartEvent")
      .attr("d", d3.symbol(d3.symbolTriangle, 30))
      .attr("transform", (i) => `translate(${scale.center(i)},${margin.top - 5}) rotate(180)`);
  };
  const changeNote = (data, i) =>
    (data.breakpoints.includes(i) ? '<div class="chartN">new period starts</div>' : "")
    + (data.events.includes(i) ? '<div class="chartN">event bin</div>' : "")
    + ((data.episodes || []).some(([first, last]) => first <= i && i <= last)
      ? '<div class="chartN">episode</div>' : "");

  const dot = (color) => `<span class="communityDot" style="background:${color}"></span>`;

  // Shares of the shown senses per bin, stacked to 100%, with the number of
  // shown occurrences sampled per bin as a dashed line on the right axis. The
  // word mix draws the same chart over words, all always shown.
  // ``bars`` draws one stacked bar per bin instead of areas, faint where a bin
  // has fewer than data.minShareSamples sampled occurrences.
  const senseMixChart = (container, data, title = "Usage mix", bars = false, select = null) => {
    const height = 380;
    const margin = {top: 30, right: 70, bottom: 70, left: 62};
    const scale = binScale(data, margin);
    const y = d3.scaleLinear([0, 1], [height - margin.bottom, margin.top]);
    const count = d3.scaleLinear().range([height - margin.bottom, margin.top]);
    const svg = d3.create("svg").attr("viewBox", [0, 0, width, height])
      .attr("class", "chartSvg").attr("role", "img");
    svg.append("text").attr("x", width / 2).attr("y", 18).attr("text-anchor", "middle")
      .attr("class", "chartTitle").text(`${title} ${sequence(data)}`);
    const layer = svg.append("g");
    drawChanges(svg, data, scale, height, margin);
    drawBinAxis(svg, data, scale, height, margin);
    svg.append("g").attr("transform", `translate(${margin.left},0)`)
      .call(d3.axisLeft(y).ticks(5, "%"));
    const countAxis = svg.append("g").attr("class", "chartCount")
      .attr("transform", `translate(${width - margin.right},0)`);
    svg.append("text").attr("x", (margin.left + width - margin.right) / 2)
      .attr("y", height - 8).attr("text-anchor", "middle").attr("class", "chartLabel")
      .text(data.xTitle);
    const yLabel = sideLabel(svg, "", 16, height, margin, -90);
    sideLabel(svg, "Sampled occurrences", width - 14, height, margin, 90,
      "chartLabel chartCount");
    const countLine = svg.append("path").attr("class", "chartCountLine");

    // With a comparison, a selector shows the mix of all documents or one group.
    let source = data.counts;
    let sourceName = "";
    let last = null;
    if (data.groups.length) {
      const label = document.createElement("label");
      label.className = "chartGroup";
      label.textContent = "Documents: ";
      const select = document.createElement("select");
      select.setAttribute("autocomplete", "off");
      select.append(new Option("all", "-1"),
        ...data.groups.map((group, g) => new Option(group, String(g))));
      select.addEventListener("change", () => {
        const g = Number(select.value);
        source = g < 0 ? data.counts : data.groupCounts[g];
        sourceName = g < 0 ? "" : data.groups[g];
        if (last) draw(last);
      });
      label.append(select);
      container.append(label);
    }

    let current = {series: [], totals: []};
    hover(svg, container, scale, height, margin, (i) => {
      const rows = current.series.map((s) => ({
        sense: data.senses[s.key], share: s[i][1] - s[i][0], n: source[i][s.key],
      })).reverse();
      return `<strong>${data.bins[i]}</strong>${sourceName ? ` · ${sourceName}` : ""} · ${
        current.totals[i]} sampled`
        + rows.map((row) => `<div>${dot(row.sense.color)}${row.sense.label} ${
          current.totals[i] ? percent(row.share) : "-"} <span class="chartN">(${
          row.n})</span></div>`).join("") + changeNote(data, i);
    }, select);
    container.append(svg.node());

    const draw = (visible) => {
      last = visible;
      const keys = data.senses.map((_sense, index) => index)
        .filter((index) => visible.has(data.senses[index].label));
      const series = d3.stack().keys(keys).value((row, key) => row[key])
        .offset(d3.stackOffsetExpand)(source);
      const totals = source.map((row) => keys.reduce((sum, key) => sum + row[key], 0));
      current = {series, totals};
      const transition = svg.transition().duration(300);
      if (data.categorical || bars) {
        const barWidth = data.categorical ? scale.x.bandwidth()
          : Math.max(1, (scale.center(1) - scale.center(0)) * 0.8);
        const left = (i) => data.categorical ? scale.x(i) : scale.center(i) - barWidth / 2;
        layer.selectAll("g").data(series, (s) => s.key).join("g")
          .attr("fill", (s) => data.senses[s.key].color)
          .selectAll("rect").data((s) => s.map((point, i) => ({point, i})))
          .join("rect").attr("x", (d) => left(d.i)).attr("width", barWidth)
          .attr("fill-opacity", (d) => totals[d.i] < data.minShareSamples ? 0.3 : 1)
          .transition(transition)
          .attr("y", (d) => y(d.point[1])).attr("height", (d) => y(d.point[0]) - y(d.point[1]));
      } else {
        const area = d3.area().x((_point, i) => scale.center(i))
          .y0((point) => y(point[0])).y1((point) => y(point[1]));
        layer.selectAll("path").data(series, (s) => s.key)
          .join((enter) => enter.append("path").attr("d", area).attr("opacity", 0))
          .attr("fill", (s) => data.senses[s.key].color)
          .transition(transition).attr("d", area).attr("opacity", 1);
      }
      count.domain([0, d3.max(totals) || 1]).nice();
      countAxis.transition(transition).call(d3.axisRight(count).ticks(5));
      countLine.datum(totals).transition(transition).attr("d",
        d3.line().x((_total, i) => scale.center(i)).y((total) => count(total)));
      yLabel.text(keys.length < data.senses.length
        ? "Share of shown usages" : "Share of sampled occurrences");
    };
    return draw;
  };

  // Occurrences per million words in each bin, with its interval band and its
  // own change points; bars on a category axis. Bins without words have no rate.
  const frequencyChart = (container, data) => {
    const height = 260;
    const margin = {top: 26, right: 30, bottom: 62, left: 62};
    const scale = binScale(data, margin);
    const color = "#111827";
    const shown = scale.bins.filter((i) => data.rates[i] !== null);
    const top = d3.max(shown, (i) => data.categorical ? data.rates[i]
      : Math.min(data.high[i], 3 * (d3.max(shown, (j) => data.rates[j]) || 1)));
    const y = d3.scaleLinear([0, top || 1], [height - margin.bottom, margin.top]).nice();
    const svg = d3.create("svg").attr("viewBox", [0, 0, width, height])
      .attr("class", "chartSvg").attr("role", "img");
    svg.append("text").attr("x", width / 2).attr("y", 16).attr("text-anchor", "middle")
      .attr("class", "chartTitle").text(`Frequency ${sequence(data)}`);
    if (data.categorical) {
      svg.append("g").attr("fill", color).attr("fill-opacity", 0.7).selectAll("rect")
        .data(shown).join("rect").attr("x", (i) => scale.x(i)).attr("width", scale.x.bandwidth())
        .attr("y", (i) => y(data.rates[i])).attr("height", (i) => y(0) - y(data.rates[i]));
    } else {
      const clip = `clip-${Math.random().toString(36).slice(2)}`;
      svg.append("clipPath").attr("id", clip).append("rect").attr("x", margin.left)
        .attr("y", margin.top).attr("width", width - margin.left - margin.right)
        .attr("height", height - margin.top - margin.bottom);
      const points = scale.bins.map((i) => data.rates[i] === null ? null : i);
      svg.append("path").attr("clip-path", `url(#${clip})`).attr("class", "chartBand")
        .datum(points).attr("fill", color)
        .attr("d", d3.area().defined((i) => i !== null).x((i) => scale.center(i))
          .y0((i) => y(data.low[i])).y1((i) => y(data.high[i])));
      svg.append("path").datum(points).attr("fill", "none").attr("stroke", color)
        .attr("stroke-width", 1.5)
        .attr("d", d3.line().defined((i) => i !== null).x((i) => scale.center(i))
          .y((i) => y(data.rates[i])));
      svg.append("g").attr("fill", color).selectAll("circle").data(shown).join("circle")
        .attr("cx", (i) => scale.center(i)).attr("cy", (i) => y(data.rates[i])).attr("r", 2.4);
    }
    drawChanges(svg, data, scale, height, margin);
    drawBinAxis(svg, data, scale, height, margin);
    svg.append("g").attr("transform", `translate(${margin.left},0)`)
      .call(d3.axisLeft(y).ticks(5));
    svg.append("text").attr("x", (margin.left + width - margin.right) / 2)
      .attr("y", height - 8).attr("text-anchor", "middle").attr("class", "chartLabel")
      .text(data.xTitle);
    sideLabel(svg, "Per million words", 16, height, margin, -90);
    const number = d3.format(",");
    const rate = d3.format(".2f");
    hover(svg, container, scale, height, margin, (i) => `<strong>${data.bins[i]}</strong>${
      data.rates[i] === null ? "<div>no words</div>" : `<div>${rate(data.rates[i])} per million words</div>${
        data.categorical ? "" : `<div class="chartN">interval ${rate(data.low[i])} to ${
          rate(data.high[i])}</div>`}<div class="chartN">about ${number(data.occurrences[i])} of ${
        number(data.words[i])} words</div>`}${changeNote(data, i)}`);
    container.append(svg.node());
  };

  // One sense on its own: its share of every bin's sampled occurrences (all
  // senses, so hiding others does not change it) and its count per bin.
  // Shares from fewer than data.minShareSamples occurrences are hollow dots
  // off the line, the others filled dots on it; the share axis fits the
  // filled dots, and a sparse share above it is a triangle at the top.
  const senseTrendChart = (container, data, key) => {
    const height = 230;
    const margin = {top: 26, right: 70, bottom: 62, left: 62};
    const sense = data.senses[key];
    const scale = binScale(data, margin);
    const totals = data.counts.map((row) => d3.sum(row));
    const counts = data.counts.map((row) => row[key]);
    const shares = counts.map((n, i) => totals[i] ? n / totals[i] : 0);
    const reliable = (i) => data.categorical || totals[i] >= data.minShareSamples;
    const solid = shares.map((share, i) => reliable(i) ? share : null);
    const sparse = scale.bins.filter((i) => totals[i] && !reliable(i));
    const band = data.low.length && !data.categorical;
    // The sense's own change points, not the mix's.
    const changes = {categorical: data.categorical,
      ...(data.senseChanges[sense.label] || {breakpoints: [], events: [], episodes: []})};
    const top = d3.max([...solid, ...(band
      ? scale.bins.filter((i) => solid[i] !== null).map((i) => data.high[i][key]) : [])])
      ?? d3.max(shares);
    const y = d3.scaleLinear([0, top || 1], [height - margin.bottom, margin.top]).nice();
    const count = d3.scaleLinear([0, d3.max(counts) || 1], [height - margin.bottom, margin.top])
      .nice();
    const svg = d3.create("svg").attr("viewBox", [0, 0, width, height])
      .attr("class", "chartSvg").attr("role", "img");
    svg.append("text").attr("x", width / 2).attr("y", 16).attr("text-anchor", "middle")
      .attr("class", "chartTitle").text(data.title || `${sense.label} ${sequence(data)}`);
    if (data.categorical) {
      svg.append("g").attr("fill", sense.color).selectAll("rect").data(shares).join("rect")
        .attr("x", (_share, i) => scale.x(i)).attr("width", scale.x.bandwidth())
        .attr("y", (share) => y(share)).attr("height", (share) => y(0) - y(share));
    } else {
      if (band) {
        // The interval band, clipped to the plot: sparse bins reach far.
        const clip = `clip-${Math.random().toString(36).slice(2)}`;
        svg.append("clipPath").attr("id", clip).append("rect").attr("x", margin.left)
          .attr("y", margin.top).attr("width", width - margin.left - margin.right)
          .attr("height", height - margin.top - margin.bottom);
        svg.append("path").attr("clip-path", `url(#${clip})`).attr("class", "chartBand")
          .datum(scale.bins.map((i) => totals[i] ? i : null)).attr("fill", sense.color)
          .attr("d", d3.area().defined((i) => i !== null).x((i) => scale.center(i))
            .y0((i) => y(data.low[i][key])).y1((i) => y(data.high[i][key])));
      }
      svg.append("path").datum(solid).attr("fill", sense.color).attr("fill-opacity", 0.2)
        .attr("stroke", sense.color).attr("stroke-width", 1.5)
        .attr("d", d3.area().defined((share) => share !== null)
          .x((_share, i) => scale.center(i)).y0(y(0)).y1((share) => y(share)));
      svg.append("g").attr("fill", sense.color).selectAll("circle")
        .data(scale.bins.filter((i) => totals[i] && reliable(i))).join("circle")
        .attr("cx", (i) => scale.center(i)).attr("cy", (i) => y(shares[i])).attr("r", 2.4);
      const ceiling = y.domain()[1];
      const marks = svg.append("g").attr("fill", "white").attr("stroke", sense.color)
        .attr("stroke-width", 1.3);
      marks.selectAll("circle").data(sparse.filter((i) => shares[i] <= ceiling)).join("circle")
        .attr("cx", (i) => scale.center(i)).attr("cy", (i) => y(shares[i])).attr("r", 3);
      marks.selectAll("path").data(sparse.filter((i) => shares[i] > ceiling)).join("path")
        .attr("d", d3.symbol(d3.symbolTriangle, 36))
        .attr("transform", (i) => `translate(${scale.center(i)},${margin.top + 4})`);
    }
    svg.append("path").datum(counts).attr("class", "chartCountLine")
      .attr("d", d3.line().x((_n, i) => scale.center(i)).y((n) => count(n)));
    drawChanges(svg, changes, scale, height, margin);
    drawBinAxis(svg, data, scale, height, margin);
    svg.append("g").attr("transform", `translate(${margin.left},0)`)
      .call(d3.axisLeft(y).ticks(4, "%"));
    svg.append("g").attr("class", "chartCount")
      .attr("transform", `translate(${width - margin.right},0)`)
      .call(d3.axisRight(count).ticks(4));
    sideLabel(svg, "Share of the bin", 16, height, margin, -90);
    sideLabel(svg, "Samples", width - 14, height, margin, 90, "chartLabel chartCount");
    hover(svg, container, scale, height, margin, (i) =>
      `<strong>${data.bins[i]}</strong><div>${dot(sense.color)}${sense.label}: ${counts[i]} of ${
        totals[i]} sampled${totals[i] ? ` (${percent(shares[i])})` : ""}</div>${
        band && totals[i] ? `<div class="chartN">interval ${percent(data.low[i][key])} to ${
          percent(data.high[i][key])}</div>` : ""}${
        totals[i] && !reliable(i) ? `<div class="chartN">fewer than ${
          data.minShareSamples} sampled</div>` : ""}${changeNote(changes, i)}`);
    container.append(svg.node());
  };

  // Each sense's share within each compared group, pooled over the bins where
  // every group has enough samples, so that groups are compared over the
  // same years; one row per shown sense, one dot and interval per group. The
  // shares and intervals come with the data.
  const comparisonChart = (container, data) => {
    const margin = {top: 54, right: 30, bottom: 40, left: 120};
    const row = 34;
    const summary = data.comparison;
    if (!summary) {
      container.textContent = "No bin has enough samples in every compared group.";
      return () => {};
    }
    const common = summary.bins;
    const totals = summary.totals;
    const offset = (g) => (g - (data.groups.length - 1) / 2) * Math.min(9, 24 / data.groups.length);
    const period = common.length === 1 ? data.bins[common[0]]
      : `${data.bins[common[0]]} to ${data.bins[common[common.length - 1]]}`;
    const tooltip = document.createElement("div");
    tooltip.className = "chartTooltip";
    tooltip.hidden = true;
    let svgNode = null;
    container.append(tooltip);
    return (visible) => {
      const senses = data.senses.map((sense, s) => ({...sense, s}))
        .filter((sense) => visible.has(sense.label));
      const height = margin.top + margin.bottom + row * Math.max(1, senses.length);
      const rows = senses.map((sense) => ({sense, groups: data.groups.map((name, g) => ({
        name, g, n: totals[g], share: summary.shares[g][sense.s],
        interval: [summary.low[g][sense.s], summary.high[g][sense.s]],
      }))}));
      const x = d3.scaleLinear([0, d3.max(rows, (r) => d3.max(r.groups, (d) => d.interval[1]))
        || 1], [margin.left, width - margin.right]).nice();
      const y = d3.scaleBand(senses.map((sense) => sense.s),
        [margin.top, height - margin.bottom]).padding(0.1);
      const svg = d3.create("svg").attr("viewBox", [0, 0, width, height])
        .attr("class", "chartSvg").attr("role", "img");
      svg.append("text").attr("x", width / 2).attr("y", 16).attr("text-anchor", "middle")
        .attr("class", "chartTitle").text(`Usage shares by group, ${period}`);
      svg.append("g").selectAll("text").data(data.groups).join("text")
        .attr("class", "chartLegend").attr("y", 38)
        .attr("x", (_name, g) => margin.left + g * 200)
        .attr("fill", (_name, g) => groupColor(data, g))
        .text((name, g) => `\u25CF ${name} (${totals[g]})`);
      svg.append("g").attr("transform", `translate(0,${height - margin.bottom})`)
        .call(d3.axisBottom(x).ticks(6, "%"));
      svg.append("g").attr("class", "comparisonGrid").selectAll("line").data(senses).join("line")
        .attr("x1", margin.left).attr("x2", width - margin.right)
        .attr("y1", (sense) => y(sense.s) + y.bandwidth() / 2)
        .attr("y2", (sense) => y(sense.s) + y.bandwidth() / 2);
      svg.append("g").selectAll("text").data(senses).join("text")
        .attr("class", "chartLabel").attr("text-anchor", "end").attr("dy", "0.35em")
        .attr("x", margin.left - 26).attr("y", (sense) => y(sense.s) + y.bandwidth() / 2)
        .text((sense) => sense.label);
      svg.append("g").selectAll("circle").data(senses).join("circle")
        .attr("cx", margin.left - 14).attr("cy", (sense) => y(sense.s) + y.bandwidth() / 2)
        .attr("r", 5).attr("fill", (sense) => sense.color);
      const marks = svg.append("g").selectAll("g").data(rows).join("g")
        .attr("transform", (r) => `translate(0,${y(r.sense.s) + y.bandwidth() / 2})`);
      const group = marks.selectAll("g").data((r) => r.groups).join("g")
        .attr("transform", (d) => `translate(0,${offset(d.g)})`)
        .attr("stroke", (d) => groupColor(data, d.g)).attr("fill", (d) => groupColor(data, d.g));
      group.append("line").attr("stroke-width", 1.5)
        .attr("x1", (d) => x(d.interval[0])).attr("x2", (d) => x(d.interval[1]));
      group.append("circle").attr("r", 4).attr("cx", (d) => x(d.share));
      svg.append("g").selectAll("rect").data(rows).join("rect").attr("class", "chartHover")
        .attr("x", margin.left).attr("width", width - margin.left - margin.right)
        .attr("y", (r) => y(r.sense.s)).attr("height", y.bandwidth())
        .on("pointerleave", () => { tooltip.hidden = true; })
        .on("pointermove", (event, r) => {
          const box = container.getBoundingClientRect();
          const [px, py] = d3.pointer(event, container);
          tooltip.innerHTML = `<strong>${dot(r.sense.color)}${r.sense.label}</strong>`
            + r.groups.map((d) => `<div>${dot(groupColor(data, d.g))}${d.name}: ${
              percent(d.share)} <span class="chartN">(of ${d.n}; ${
              percent(d.interval[0])} to ${percent(d.interval[1])})</span></div>`).join("");
          tooltip.hidden = false;
          tooltip.style.left = `${px + 12}px`;
          tooltip.style.top = `${py + 12}px`;
          tooltip.style.transform = px > box.width * 0.7 ? "translateX(calc(-100% - 24px))" : "";
        });
      svgNode?.remove();
      svgNode = svg.node();
      container.prepend(svgNode);
    };
  };

  // Span averages of all occurrences (grey, always shown) and of each sense on
  // the drift axes: Axis 1 across and Axis 2 up, or the spans across and Axis
  // 1 up with one axis. Paths run from light to dark in axis order, with
  // outlined first and last points and an arrow on the last step.
  const driftPathChart = (container, data) => {
    const height = 420;
    const margin = {top: 26, right: 120, bottom: 48, left: 58};
    const paths = data.paths.map((path) => ({...path, xy: path.points.map(([span, a, b]) =>
      data.twoAxes ? [a, b, span] : [span, a, span])}));
    const padded = (values) => {
      const [low, high] = d3.extent(values);
      const pad = ((high - low) || 1) * 0.06;
      return [low - pad, high + pad];
    };
    const all = paths.flatMap((path) => path.xy);
    const across = [margin.left, width - margin.right];
    const up = [height - margin.bottom, margin.top];
    // Both axes are in SD, so with two they get the same pixels per SD: the
    // tighter range sets the scale and the other widens around its centre.
    const equal = (xs, ys) => {
      const [x0, x1] = padded(xs);
      const [y0, y1] = padded(ys);
      const unit = Math.min((across[1] - across[0]) / (x1 - x0), (up[0] - up[1]) / (y1 - y0));
      const half = (range) => (range[1] - range[0]) / unit / 2;
      const xMid = (x0 + x1) / 2;
      const yMid = (y0 + y1) / 2;
      return [
        d3.scaleLinear([xMid - half(across), xMid + half(across)], across),
        d3.scaleLinear([yMid - (up[0] - up[1]) / unit / 2, yMid + (up[0] - up[1]) / unit / 2], up),
      ];
    };
    const [x, y] = data.twoAxes ? equal(all.map((p) => p[0]), all.map((p) => p[1])) : [
      d3.scalePoint(d3.range(data.spans.length), across).padding(0.3),
      d3.scaleLinear(padded(all.map((p) => p[1])), up),
    ];
    const svg = d3.create("svg").attr("viewBox", [0, 0, width, height])
      .attr("class", "chartSvg").attr("role", "img");
    svg.append("text").attr("x", width / 2).attr("y", 16).attr("text-anchor", "middle")
      .attr("class", "chartTitle").text("Span averages on the drift axes (SD)");
    const xAxis = data.twoAxes ? d3.axisBottom(x).ticks(6)
      : d3.axisBottom(x).tickFormat((i) => data.spans[i]);
    const ticks = svg.append("g").attr("transform", `translate(0,${height - margin.bottom})`)
      .call(xAxis);
    if (!data.twoAxes) ticks.selectAll("text").style("font-size", "9px");
    svg.append("g").attr("transform", `translate(${margin.left},0)`).call(d3.axisLeft(y).ticks(6));
    for (const [value, scale, vertical] of [[0, x, true], [0, y, false]]) {
      if (!data.twoAxes && vertical) continue;
      const at = scale(value);
      svg.append("line").attr("stroke", "#d1d5db").attr("stroke-dasharray", "3,3")
        .attr("x1", vertical ? at : margin.left).attr("x2", vertical ? at : width - margin.right)
        .attr("y1", vertical ? margin.top : at).attr("y2", vertical ? height - margin.bottom : at);
    }
    svg.append("text").attr("x", (margin.left + width - margin.right) / 2)
      .attr("y", height - 8).attr("text-anchor", "middle").attr("class", "chartLabel")
      .text(data.twoAxes ? "Axis 1" : "Span");
    sideLabel(svg, data.twoAxes ? "Axis 2" : "Axis 1", 16, height, margin, -90);
    // Each axis's ends in their colors: the minus end low or left, the plus end
    // high or right.
    const [minus, plus] = data.ends;
    const endLabel = (end, x0, y0, anchor, angle = 0) => svg.append("text")
      .attr("class", "geometryLabel").attr("fill", end.color).attr("text-anchor", anchor)
      .attr("transform", `translate(${x0},${y0}) rotate(${angle})`).text(end.label);
    if (data.twoAxes) {
      endLabel(minus, margin.left, height - 8, "start");
      endLabel(plus, width - margin.right, height - 8, "end");
    }
    endLabel(minus, 30, height - margin.bottom, "start", -90);
    endLabel(plus, 30, margin.top, "end", -90);
    const marker = svg.append("defs").append("marker").attr("id",
      `arrow-${Math.random().toString(36).slice(2)}`).attr("viewBox", "0 0 10 10")
      .attr("refX", 9).attr("refY", 5).attr("markerWidth", 7).attr("markerHeight", 7)
      .attr("orient", "auto-start-reverse");
    marker.append("path").attr("d", "M0,0L10,5L0,10z").attr("fill", "context-stroke");
    const shades = (color) => {
      const base = d3.rgb(color);
      const mix = (white, weight) => d3.rgb(
        white * 255 + weight * base.r, white * 255 + weight * base.g, white * 255 + weight * base.b);
      return {light: mix(0.68, 0.32), dark: mix(0, 0.72)};
    };
    const layer = svg.append("g");
    const tooltip = document.createElement("div");
    tooltip.className = "chartTooltip";
    tooltip.hidden = true;
    container.append(svg.node(), tooltip);
    let hoverRect = null;
    return (visible) => {
      const shown = paths.filter((path) => path.label === data.all || visible.has(path.label));
      // The grey path of all occurrences on top, so senses do not hide it.
      const ordered = [...shown.filter((p) => p.label !== data.all),
        ...shown.filter((p) => p.label === data.all)];
      layer.selectAll("*").remove();
      for (const path of ordered) {
        const group = layer.append("g");
        const {light, dark} = shades(path.color);
        const last = path.xy.length - 1;
        const at = (step) => d3.interpolateRgb(light, dark)(last ? step / last : 1);
        const xy = path.xy.map(([a, b]) => [x(a), y(b)]);
        const wide = path.label === data.all ? 2.6 : 1.3;
        for (let step = 0; step < last; step += 1) {
          const segment = group.append("line").attr("x1", xy[step][0]).attr("y1", xy[step][1])
            .attr("x2", xy[step + 1][0]).attr("y2", xy[step + 1][1])
            .attr("stroke", at(step + 0.5)).attr("stroke-width", wide);
          if (step === last - 1) segment.attr("marker-end", `url(#${marker.attr("id")})`);
        }
        group.selectAll("circle.step").data(xy).join("circle").attr("cx", (d) => d[0])
          .attr("cy", (d) => d[1]).attr("r", 1.8).attr("fill", (_d, i) => at(i));
        group.selectAll("circle.end").data([0, last]).join("circle")
          .attr("cx", (i) => xy[i][0]).attr("cy", (i) => xy[i][1]).attr("r", 4)
          .attr("fill", (i) => at(i)).attr("stroke", "black").attr("stroke-width", 0.7);
        // The grey path's label goes below its end, the senses' above theirs.
        const below = path.label === data.all;
        group.append("text").attr("class", "geometryLabel").attr("x", xy[last][0] + 6)
          .attr("y", xy[last][1] + (below ? 16 : -6)).attr("fill", dark).text(path.label);
      }
      const items = ordered.flatMap((path) => path.xy.map((p, step) =>
        ({path, p, step, px: x(p[0]), py: y(p[1])})));
      const delaunay = d3.Delaunay.from(items, (d) => d.px, (d) => d.py);
      hoverRect?.remove();
      hoverRect = svg.append("rect").attr("class", "chartHover").attr("width", width)
        .attr("height", height)
        .on("pointerleave", () => { tooltip.hidden = true; })
        .on("pointermove", (event) => {
          const [mx, my] = d3.pointer(event, svg.node());
          const i = items.length ? delaunay.find(mx, my) : -1;
          if (i < 0 || Math.hypot(items[i].px - mx, items[i].py - my) > 10) {
            tooltip.hidden = true;
            return;
          }
          const {path, step} = items[i];
          const [, a, b] = path.points[step];
          const value = d3.format("+.2f");
          tooltip.innerHTML = `${dot(path.color)}${path.label} · ${data.spans[path.points[step][0]]}`
            + `<div class="chartN">Axis 1 ${value(a)}${b === null ? "" : `, Axis 2 ${value(b)}`}</div>`;
          tooltip.hidden = false;
          const box = svg.node().getBoundingClientRect();
          const host = container.getBoundingClientRect();
          const left = box.left - host.left + items[i].px / width * box.width;
          tooltip.style.left = `${left + 12}px`;
          tooltip.style.top = `${box.top - host.top + items[i].py / height * box.height + 12}px`;
          tooltip.style.transform = left > host.width * 0.75 ? "translateX(calc(-100% - 24px))" : "";
        });
    };
  };

  // Export: a dialog narrows a concept's sampled occurrences to a range of bins,
  // usages, concept words and metadata values, and picks a format. Served by
  // `tracecc serve`, the page downloads the export directly; opened as a file,
  // it saves the selection for `tracecc export`.
  const assignments = document.body.dataset.assignments || "";
  const showFields = JSON.parse(document.body.dataset.showFields || "[]");
  const served = location.protocol.startsWith("http")
    ? fetch("export").then((response) => response.ok).catch(() => false)
    : Promise.resolve(false);
  const element = (tag, attributes = {}, ...children) => {
    const node = document.createElement(tag);
    Object.entries(attributes).forEach(([key, value]) => { node[key] = value; });
    node.append(...children);
    return node;
  };
  const download = (blob, filename) => {
    const link = element("a", {href: URL.createObjectURL(blob), download: filename});
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  };
  const checkboxes = (legend, labels, checked) => {
    const boxes = labels.map((label) => element("input",
      {type: "checkbox", value: label, checked: checked(label)}));
    const set = element("fieldset", {className: "exportChoices"}, element("legend", {}, legend),
      ...boxes.map((box) => element("label", {}, box, ` ${box.value}`)));
    // Every box checked selects everything, so the selection names none.
    const chosen = () => boxes.every((box) => box.checked) ? []
      : boxes.filter((box) => box.checked).map((box) => box.value);
    return {set, chosen, labels};
  };
  // ``only`` names the one usage to preselect, from that usage's panel.
  const openExport = (section, data, first, last, done, only = null) => {
    const concept = section.closest("section.tab")?.id || "";
    const visible = visibleSenses(section);
    const bins = (selected) => element("select", {},
      ...data.bins.map((label, i) => element("option", {value: label, selected: i === selected},
        label)));
    const from = bins(first);
    const to = bins(last);
    const usages = checkboxes("Usages", data.senses.map((sense) => sense.label),
      (label) => (only ? label === only : visible.has(label)));
    const wordMix = section.querySelector(".wordMix");
    const words = wordMix ? checkboxes("Concept words",
      JSON.parse(wordMix.dataset.wordMix).senses.map((word) => word.label), () => true) : null;
    const fields = showFields.map((path) => [path, element("input",
      {type: "text", placeholder: "all values; or values separated by commas"})]);
    const contextWords = element("input", {type: "number", min: 1, max: 500, value: 30});
    const format = element("select", {},
      ...["csv", "json", "jsonl", "parquet"].map((name) => element("option", {value: name}, name)));
    // "All concepts" exports every concept of the report; usages and words are
    // a concept's own, so that choice leaves them out.
    const scope = element("select", {},
      element("option", {value: concept}, concept),
      element("option", {value: ""}, "All concepts"));
    const status = element("p", {className: "exportStatus"});
    const submit = element("button", {type: "submit", className: "exportSubmit"}, "Download");
    const cancel = element("button", {type: "button"}, "Cancel");
    const form = element("form", {method: "dialog"},
      element("h3", {}, "Export occurrences"),
      element("p", {className: "exportNote"}, "The report's sampled occurrences, with the "
        + "usage the report gives each, their position on each drift axis and a passage "
        + "around each. Everything is selected; narrow it below."),
      element("div", {className: "exportRange"}, element("label", {}, "Concepts ", scope)),
      element("div", {className: "exportRange"}, element("label", {}, "From ", from),
        element("label", {}, " to ", to)),
      usages.set, ...(words ? [words.set] : []),
      ...fields.map(([path, input]) => element("label", {className: "exportField"},
        `${path.replace(/^\$\./, "")} `, input)),
      element("div", {className: "exportRange"},
        element("label", {}, "Passage words on each side ", contextWords),
        element("label", {}, " Format ", format)),
      status, element("div", {className: "exportButtons"}, cancel, submit));
    const dialog = element("dialog", {className: "exportDialog"}, form);
    document.body.append(dialog);
    const close = () => { dialog.close(); dialog.remove(); done(); };
    cancel.addEventListener("click", close);
    dialog.addEventListener("cancel", close);
    scope.addEventListener("change", () => {
      usages.set.disabled = !scope.value;
      if (words) words.set.disabled = !scope.value;
    });
    const spec = () => {
      const selection = {assignments, bins: [from.value, to.value],
        context_words: Number(contextWords.value) || 30, format: format.value,
        columns: showFields};
      const values = fields.map(([path, input]) => [path, input.value.split(",")
        .map((value) => value.trim()).filter(Boolean)]).filter(([, list]) => list.length);
      if (values.length) selection.fields = Object.fromEntries(values);
      if (!scope.value) return selection;
      selection.concepts = [concept];
      if (usages.chosen().length) selection.usages = usages.chosen();
      // The word mix's "Other" stands for the words beyond those it lists, so
      // with it checked the unchecked words are excluded instead.
      const chosenWords = words?.chosen() || [];
      if (chosenWords.includes("Other")) {
        selection.exclude_words = words.labels.filter((label) => !chosenWords.includes(label));
      } else if (chosenWords.length) {
        selection.words = chosenWords;
      }
      return selection;
    };
    served.then((ok) => {
      if (ok) return;
      submit.textContent = "Save selection";
      status.textContent = "Opened as a file, this page cannot read the database: it saves "
        + "the selection, which `tracecc export selection.json` (run next to this report) "
        + "turns into the export.";
    });
    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const selection = spec();
      if (!(await served)) {
        download(new Blob([JSON.stringify(selection, null, 1)], {type: "application/json"}),
          "selection.json");
        close();
        return;
      }
      submit.disabled = true;
      status.textContent = "Exporting…";
      try {
        const response = await fetch("export", {method: "POST", body: JSON.stringify(selection),
          headers: {"Content-Type": "application/json"}});
        if (!response.ok) throw new Error(await response.text());
        const header = response.headers.get("Content-Disposition") || "";
        const name = decodeURIComponent(header.split("''")[1] || `export.${selection.format}`);
        download(await response.blob(), name);
        status.textContent = `Exported ${response.headers.get("X-Export-Rows")} occurrences.`;
        setTimeout(close, 1200);
      } catch (error) {
        status.textContent = `Export failed: ${error.message}`;
      } finally {
        submit.disabled = false;
      }
    });
    dialog.showModal();
  };

  const apply = (section, sense, shown) => {
    section.querySelectorAll("[data-sense]").forEach((element) => {
      if (element.dataset.sense === sense) element.classList.toggle("senseHidden", !shown);
    });
  };
  const sections = new Map();
  const build = (section) => {
    if (sections.has(section)) return;
    const mix = section.querySelector(".senseMix");
    if (!mix) return;
    const data = JSON.parse(mix.dataset.senseMix);
    const frequency = section.querySelector(".frequencyChart");
    if (frequency) frequencyChart(frequency, JSON.parse(frequency.dataset.frequency));
    section.querySelectorAll(".driftTrend").forEach((drift) => {
      const driftData = JSON.parse(drift.dataset.drift);
      senseMixChart(drift, driftData, driftData.title, true)(
        new Set(driftData.senses.map((end) => end.label)));
    });
    const words = section.querySelector(".wordMix");
    if (words) {
      const wordData = JSON.parse(words.dataset.wordMix);
      senseMixChart(words, wordData, "Word mix")(
        new Set(wordData.senses.map((word) => word.label)));
    }
    const keyOf = new Map(data.senses.map((sense, index) => [sense.label, index]));
    const exporting = (first, last, done) => openExport(section, data, first, last, done);
    const redrawMix = senseMixChart(mix, data, "Usage mix", false,
      assignments ? exporting : null);
    if (assignments) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "exportButton";
      button.textContent = "Export occurrences…";
      button.title = "Export the occurrences of this concept or of all concepts; dragging "
        + "across the usage mix exports a range of bins";
      button.addEventListener("click", () => exporting(0, data.bins.length - 1, () => {}));
      mix.before(button);
      section.querySelectorAll(".binnedSenseCluster[data-sense]").forEach((panel) => {
        const usage = panel.dataset.sense;
        if (!keyOf.has(usage)) return;
        const header = panel.querySelector(".inventoryCommunityHeader");
        const export_ = element("button", {type: "button", className: "exportButton usageExport",
          title: `Export the occurrences of ${usage}`}, "Export…");
        export_.addEventListener("click",
          () => openExport(section, data, 0, data.bins.length - 1, () => {}, usage));
        header?.append(export_);
      });
    }
    const comparison = section.querySelector(".senseComparison");
    const redrawComparison = comparison && data.groups.length
      ? comparisonChart(comparison, data) : () => {};
    section.querySelectorAll(".senseTrend").forEach((trend) => {
      const key = keyOf.get(trend.dataset.senseTrend);
      if (key !== undefined) senseTrendChart(trend, data, key);
    });
    const drift = section.querySelector(".driftPaths");
    const redrawDrift = drift
      ? driftPathChart(drift, JSON.parse(drift.dataset.driftPaths)) : () => {};
    const redraw = (visible) => {
      redrawMix(visible);
      redrawComparison(visible);
      redrawDrift(visible);
    };
    sections.set(section, redraw);
    section.querySelectorAll("input[data-sense-toggle]")
      .forEach((box) => apply(section, box.value, box.checked));
    redraw(visibleSenses(section));
  };
  const observer = new IntersectionObserver((entries) => entries.forEach((entry) => {
    if (!entry.isIntersecting) return;
    build(entry.target);
    observer.unobserve(entry.target);
  }), {rootMargin: "800px 0px"});
  document.querySelectorAll(".senseInventory").forEach((section) => observer.observe(section));

  const redraw = (section) => {
    build(section);
    sections.get(section)?.(visibleSenses(section));
  };
  document.addEventListener("change", (event) => {
    const box = event.target;
    if (!box.matches("input[data-sense-toggle]")) return;
    const section = box.closest(".senseInventory");
    apply(section, box.value, box.checked);
    redraw(section);
  });
  document.addEventListener("click", (event) => {
    const button = event.target;
    if (!button.matches("button[data-sense-all]")) return;
    const section = button.closest(".senseInventory");
    const shown = button.dataset.senseAll === "1";
    section.querySelectorAll("input[data-sense-toggle]").forEach((box) => {
      box.checked = shown;
      apply(section, box.value, shown);
    });
    redraw(section);
  });

  // Tabs: the URL's fragment names the tab shown, the overview by default.
  // Charts are drawn when their tab first shows (the observer above).
  const tabs = [...document.querySelectorAll("section.tab")];
  const links = [...document.querySelectorAll("nav.tabs a")];
  // A fragment naming a place inside a tab (a method on the overview) shows
  // that tab and scrolls to the place.
  const showTab = () => {
    const name = decodeURIComponent(location.hash.slice(1));
    const target = name ? document.getElementById(name) : null;
    const shown = target?.closest("section.tab") || tabs[0];
    if (!shown) return;
    tabs.forEach((tab) => { tab.hidden = tab !== shown; });
    links.forEach((link) => {
      const active = decodeURIComponent(link.hash.slice(1)) === shown.id;
      link.classList.toggle("tabActive", active);
      if (active) link.scrollIntoView({block: "nearest", inline: "nearest"});
    });
    if (target && target !== shown) target.scrollIntoView();
    else window.scrollTo(0, 0);
  };
  window.addEventListener("hashchange", showTab);
  showTab();
})();
