/* MG.ui.charts: draw MG.chartspec figures with Plotly.
 *
 * plotly.js is embedded in the page (so it works offline) as inert text, <script type="text/plain"
 * id="mg-plotly">, and only evaluated when the first chart is drawn, so the explorer starts as
 * fast as before. The theme follows the explorer's (light, dark, or the system setting).
 */
(function (MG) {
  "use strict";
  const { h } = MG.ui;

  let loading = null;
  const CONFIG = { displaylogo: false, responsive: true, modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d", "toggleSpikelines"],
    toImageButtonOptions: { format: "svg", scale: 1 } };

  function theme() {
    const el = document.getElementById("mg-chart-theme");
    return el ? JSON.parse(el.textContent) : null;
  }

  /** Whether this page carries Plotly (pages built without the plotly package do not). */
  function available() {
    return !!document.getElementById("mg-plotly") && !!theme();
  }

  function load() {
    if (window.Plotly) return Promise.resolve(window.Plotly);
    if (!loading) {
      loading = new Promise((resolve, reject) => {
        const src = document.getElementById("mg-plotly");
        if (!src) return reject(new Error("this page was built without Plotly"));
        const url = URL.createObjectURL(new Blob([src.textContent], { type: "text/javascript" }));
        const s = document.createElement("script");
        s.src = url;
        s.onload = () => { URL.revokeObjectURL(url); resolve(window.Plotly); };
        s.onerror = () => reject(new Error("Plotly could not be loaded"));
        document.head.appendChild(s);
      });
    }
    return loading;
  }

  function mode() {
    const t = document.documentElement.dataset.theme;
    if (t === "dark" || t === "light") return t;
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }

  /**
   * A chart element. `build(theme, mode)` returns {data, layout}; `caption` says what it shows
   * (also its accessible name). Redrawn in the right theme whenever the panel re-renders.
   */
  function chart(build, caption) {
    const plot = h("div", { class: "chart-plot", role: "img", "aria-label": caption });
    const box = h("figure", { class: "chart" }, plot, h("figcaption", { class: "faint small" }, caption));
    if (!available()) {
      plot.replaceWith(h("p", { class: "faint small" }, "Charts need a page built with the plotly package installed."));
      return box;
    }
    const spec = build(theme(), mode());
    plot.style.height = (spec.layout.height || 300) + "px";
    load().then((Plotly) => {
      if (plot.isConnected || document.contains(box)) Plotly.react(plot, spec.data, spec.layout, CONFIG);
      else requestAnimationFrame(() => Plotly.react(plot, spec.data, spec.layout, CONFIG));
    }).catch((e) => plot.replaceWith(h("p", { class: "faint small" }, e.message)));
    return box;
  }

  MG.ui.charts = { chart, load, available, mode, theme };
})(globalThis.MG);
