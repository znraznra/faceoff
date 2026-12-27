"""Look of the FaceOff "studio" UI (ui.layout: studio).

One dark theme with a lime accent: a create panel on the left (scrolls on its
own, Swap fixed at its foot) and a result canvas on the right. Below 820 px the
two stack and the header links fold into a burger menu.

Gradio prefixes every custom rule with its own container, so a selector may
not start at ``body``: state classes live on elements inside the app (for
example ``#fo-top.fo-menu``).
"""

import gradio as gr

HEAD = """
<meta name="viewport" content="width=device-width, initial-scale=1">
<script>
  (function () {
    const apply = () => document.body.classList.add('dark');
    if (document.body) apply(); else document.addEventListener('DOMContentLoaded', apply);
    const top = () => document.querySelector('#fo-top');
    const close = () => top() && top().classList.remove('fo-menu');
    document.addEventListener('click', (e) => {
      if (!top() || !top().classList.contains('fo-menu')) return;
      if (e.target.closest('#fo-burger')) return;
      if (e.target.closest('#fo-nav label')) { setTimeout(close, 50); return; }
      if (!e.target.closest('#fo-nav')) close();
    });
    document.addEventListener('keydown', (e) => { if (e.key === 'Escape') close(); });
  })();
</script>
"""

CSS = """
:root, .dark {
  --fo-bg: #0a0a0b; --fo-panel: #131315; --fo-card: #1b1b1e; --fo-line: #2a2a30;
  --fo-text: #f2f2f3; --fo-dim: #9a9aa3; --fo-accent: #d4ff3a; --fo-accent-ink: #101400;
  --fo-top: 58px; --fo-gap: 14px;
}
body, .gradio-container { background: var(--fo-bg) !important; color: var(--fo-text); }
.gradio-container { max-width: none !important; padding: 0 var(--fo-gap) !important; }
.gradio-container .main, .gradio-container .main.fillable { padding-left: 0 !important; padding-right: 0 !important; }
footer { display: none !important; }
.dark { color-scheme: dark; }
.fo-hidden-scroll::-webkit-scrollbar, #fo-scroll::-webkit-scrollbar { width: 6px; }
#fo-scroll::-webkit-scrollbar-thumb { background: var(--fo-line); border-radius: 3px; }

/* ---------- top bar ---------- */
#fo-top { height: var(--fo-top); align-items: center; flex-wrap: nowrap !important; gap: 16px; }
#fo-top > * { min-width: 0 !important; }
#fo-brand-wrap { flex: 0 0 130px !important; max-width: 130px; }
.fo-brand { display: flex; align-items: center; gap: 9px; font-weight: 700; font-size: 18px; letter-spacing: -.02em; white-space: nowrap; }
.fo-brand i { width: 28px; height: 28px; border-radius: 8px; background: var(--fo-accent); color: var(--fo-accent-ink); display: grid; place-items: center; font-style: normal; font-size: 15px; flex: none; }
#fo-nav { flex: 0 0 auto !important; width: auto !important; }
#fo-nav .wrap { gap: 2px !important; background: transparent !important; flex-wrap: nowrap !important; }
#fo-nav label { background: transparent !important; border: none !important; box-shadow: none !important; color: var(--fo-dim) !important; font-weight: 600; padding: 6px 12px !important; border-radius: 10px !important; }
#fo-nav label.selected { color: var(--fo-text) !important; background: var(--fo-card) !important; }
#fo-nav label input { display: none; }
/* Option labels: Gradio keeps an 8 px gap for the radio dot even when the dot is hidden.
   Remove it so the text sits in the exact centre of every button. */
#fo-nav label span, #fo-mode label span, #fo-quality label span, #fo-libfilter label span, .fo-grid label span { margin: 0 !important; }
#fo-nav label, #fo-mode label, #fo-quality label, #fo-libfilter label, .fo-grid label { justify-content: center !important; align-items: center !important; text-align: center; line-height: 1.2; }

/* Burger button: hidden on wide screens. Icon drawn in CSS so it is exactly centred. */
#fo-burger { display: none !important; flex: none !important; width: 38px; min-width: 38px !important; max-width: 38px; height: 34px; padding: 0 !important;
  font-size: 0 !important; background: var(--fo-card) !important; border: 1px solid var(--fo-line) !important; position: relative; }
#fo-burger::before { content: ""; position: absolute; left: 50%; top: 50%; width: 16px; height: 2px; border-radius: 1px; background: var(--fo-text);
  transform: translate(-50%, -50%); box-shadow: 0 -5px 0 var(--fo-text), 0 5px 0 var(--fo-text); transition: .15s; }
#fo-top.fo-menu #fo-burger::before { box-shadow: none; transform: translate(-50%, -50%) rotate(45deg); }
#fo-top.fo-menu #fo-burger::after { content: ""; position: absolute; left: 50%; top: 50%; width: 16px; height: 2px; border-radius: 1px; background: var(--fo-text);
  transform: translate(-50%, -50%) rotate(-45deg); }
#fo-power { display: grid !important; place-items: center; line-height: 1; }

#fo-status-wrap { flex: 1 1 0 !important; min-width: 0 !important; overflow: hidden; }
.fo-status { display: flex; justify-content: flex-end; align-items: center; gap: 14px; font-size: 12px; color: var(--fo-dim); white-space: nowrap; }
.fo-dot { display: inline-flex; align-items: center; gap: 6px; }
.fo-dot i { width: 7px; height: 7px; border-radius: 50%; background: #3ddc84; }
.fo-dot i.busy { background: #ffb020; animation: fo-pulse 1s infinite; }
@keyframes fo-pulse { 50% { opacity: .3; } }
.fo-vram { display: inline-flex; align-items: center; gap: 8px; }
.fo-meter { width: 50px; height: 4px; border-radius: 2px; background: var(--fo-line); overflow: hidden; }
.fo-meter span { display: block; height: 100%; background: var(--fo-accent); transition: width .6s; }
#fo-power { flex: none !important; min-width: 38px !important; max-width: 38px; height: 34px; padding: 0 !important; background: var(--fo-card) !important; border: 1px solid var(--fo-line) !important; color: var(--fo-dim) !important; }
#fo-power:hover { color: #ff6b6b !important; }

/* ---------- main: panel + canvas fill the window ---------- */
#fo-main { height: calc(100dvh - var(--fo-top) - 48px); flex-wrap: nowrap !important; gap: var(--fo-gap); align-items: stretch; }

/* The panel is a fixed frame: a scroll area on top, the Swap footer below.
   Nothing inside the scroll area can move the footer or the canvas. */
#fo-panel { flex: 0 0 380px !important; max-width: 380px; min-width: 0 !important; height: 100%; padding: 0 !important; gap: 0 !important;
  display: flex !important; flex-direction: column !important; flex-wrap: nowrap !important; overflow: hidden;
  background: var(--fo-panel); border: 1px solid var(--fo-line); border-radius: 20px; }
#fo-scroll { flex: 1 1 auto !important; min-height: 0 !important; overflow-y: auto; overflow-x: hidden; padding: 14px 8px !important; gap: 14px !important; flex-wrap: nowrap !important; scrollbar-gutter: stable both-edges; }
#fo-scroll > * { flex: 0 0 auto !important; min-width: 0 !important; }
#fo-foot { flex: 0 0 auto !important; padding: 12px 14px !important; gap: 8px !important; border-top: 1px solid var(--fo-line); flex-wrap: nowrap !important; background: var(--fo-panel); }
#fo-panel .block:not(.fo-up):not(.fo-person), #fo-panel .form { background: transparent !important; box-shadow: none !important; }
#fo-panel .form { border: none !important; }
#fo-panel .block:not(.fo-up):not(.fo-person), #fo-panel .html-container { padding: 0 !important; }
#fo-panel .form { gap: 14px !important; }

#fo-canvas { height: 100%; min-width: 0 !important; background: var(--fo-panel); border: 1px solid var(--fo-line); border-radius: 20px;
  padding: 14px !important; gap: 12px !important; position: relative; flex-wrap: nowrap; overflow: hidden; }

/* mode switch */
#fo-mode .wrap { display: grid !important; grid-template-columns: repeat(3, 1fr); gap: 4px !important; background: var(--fo-bg); padding: 4px; border-radius: 14px; border: 1px solid var(--fo-line); }
#fo-mode label { justify-content: center; margin: 0 !important; padding: 10px 0 !important; border-radius: 10px !important; border: none !important;
  background: transparent !important; box-shadow: none !important; font-weight: 650; font-size: 14px; color: var(--fo-dim) !important; }
#fo-mode label input { display: none; }
#fo-mode label.selected { background: var(--fo-card) !important; color: var(--fo-text) !important; box-shadow: inset 0 0 0 1px var(--fo-line) !important; }

/* labels and section headers */
.fo-label { display: flex; flex-direction: column; gap: 2px; font-size: 12px; font-weight: 650; text-transform: uppercase; letter-spacing: .06em; color: var(--fo-text); margin-bottom: -6px; }
.fo-label span { text-transform: none; letter-spacing: 0; font-weight: 400; font-size: 11.5px; color: var(--fo-dim); line-height: 1.35; }
.fo-sec { display: flex; flex-direction: column; gap: 3px; margin-bottom: -4px; }
.fo-sec b { font-size: 14px; font-weight: 650; }
.fo-sec span { font-size: 12px; color: var(--fo-dim); line-height: 1.4; }
#fo-panel [data-testid="block-info"], #fo-panel .info { font-size: 12px !important; color: var(--fo-dim) !important; line-height: 1.4 !important; }

/* uploads, side by side */
#fo-inputs { flex-wrap: nowrap !important; gap: 10px; align-items: stretch; }
#fo-inputs > .column { min-width: 0 !important; gap: 10px !important; }
.fo-up { border: 1px dashed #3a3a42 !important; border-radius: 14px !important; background: var(--fo-card) !important; overflow: hidden; padding: 0 !important; }
.fo-up:hover { border-color: var(--fo-accent) !important; }
.fo-up .wrap { font-size: 0 !important; color: var(--fo-dim); }
.fo-up .wrap::after { content: "Drop or click"; font-size: 13px; }
.fo-up [data-testid="block-label"] { display: none !important; }
.fo-up .source-selection { display: none !important; }
.fo-up .image-container, .fo-up .upload-container, .fo-up .upload-wrapper { height: 100% !important; }
.fo-up button.center, .fo-up .wrap { display: flex !important; flex-direction: column; align-items: center; justify-content: center; height: 100%; }
#fo-faces .grid-container { grid-template-columns: repeat(auto-fill, minmax(64px, 1fr)) !important; gap: 6px !important; padding: 6px !important; }

/* who goes where */
.fo-people { display: grid !important; grid-template-columns: repeat(auto-fill, minmax(100px, 1fr)); gap: 8px; }
.fo-person { background: var(--fo-card) !important; border-radius: 12px !important; padding: 6px !important; gap: 6px !important; border: 1px solid var(--fo-line) !important; min-width: 0 !important; }
.fo-person img { border-radius: 8px; object-fit: cover !important; margin: 0 auto; }
.fo-person .wrap-inner { padding-right: 4px; }

/* quality preset */
#fo-quality .wrap { display: grid !important; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 6px !important; }
#fo-quality label, #fo-libfilter label { justify-content: center; margin: 0 !important; padding: 8px 0 !important; border-radius: 10px !important;
  background: var(--fo-card) !important; border: 1px solid var(--fo-line) !important; box-shadow: none !important; font-size: 13px; min-width: 0 !important; }
#fo-quality label input, #fo-libfilter label input { display: none; }
#fo-quality label.selected, #fo-libfilter label.selected { border-color: var(--fo-accent) !important; color: var(--fo-accent) !important; }

/* settings sections as tabs */
#fo-settings { border: 1px solid var(--fo-line) !important; border-radius: 14px !important; padding: 0 !important; overflow: visible; }
#fo-settings { gap: 0 !important; }
#fo-settings .tabitem { margin: 0 !important; }
/* section-level headings share one style */
#fo-quality [data-testid="block-info"] { font-size: 12px; font-weight: 650; text-transform: uppercase; letter-spacing: .06em; color: var(--fo-text) !important; }
#fo-quality .info-text { margin-top: 2px; font-size: 11.5px !important; }
#fo-settings > .tab-wrapper { padding: 4px; margin: 0 !important; height: auto !important; border-bottom: 1px solid var(--fo-line); }
#fo-settings .tab-container { gap: 2px; height: auto !important; }
#fo-settings .tab-container button { flex: 1 1 0; justify-content: center; text-align: center; padding: 7px 4px !important; border-radius: 9px !important; font-size: 13px; font-weight: 600; border: none !important; color: var(--fo-dim); }
#fo-settings .tab-container button.selected { background: var(--fo-card) !important; color: var(--fo-text) !important; }
#fo-settings .tab-container button.selected::after { display: none !important; }
#fo-settings .tabitem { padding: 14px 12px !important; border: none !important; }
#fo-settings .tabitem > .column { gap: 14px !important; }

/* sliders: label and help text on top, number box under it, never squeezed */
#fo-panel .head { flex-wrap: wrap !important; row-gap: 6px; }
#fo-panel .head > :first-child { flex: 1 1 100% !important; min-width: 0; }
#fo-panel .head .tab-like-container { margin-left: auto; }

/* choice groups: equal-width grid, text centred */
.fo-grid .wrap { display: grid !important; grid-template-columns: repeat(auto-fit, minmax(84px, 1fr)); gap: 6px !important; }
.fo-grid-wide .wrap { grid-template-columns: 1fr !important; }
.fo-grid .wrap { overflow: visible !important; }
.fo-grid label { justify-content: center; margin: 0 !important; min-width: 0 !important; padding: 8px 4px !important;
  border-radius: 10px !important; background: var(--fo-card) !important; border: 1px solid var(--fo-line) !important;
  box-shadow: none !important; font-size: 13px; text-align: center; }
.fo-grid label input { display: none; }
.fo-grid label span { margin: 0 !important; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.fo-grid label.selected { border-color: var(--fo-accent) !important; color: var(--fo-accent) !important; }

/* model card */
.fo-card { background: var(--fo-card); border: 1px solid var(--fo-line); border-radius: 12px; padding: 12px; }
.fo-card-top { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; }
.fo-card-top span { font-size: 12px; color: var(--fo-dim); }
.fo-card p { font-size: 12.5px; color: var(--fo-dim); margin: 6px 0 10px; line-height: 1.45; }
.fo-rates { display: grid; grid-template-columns: 1fr 1fr; gap: 6px 14px; }
.fo-rate { display: flex; justify-content: space-between; align-items: center; font-size: 12px; cursor: help; }
.fo-rate b { display: flex; gap: 3px; }
.fo-rate i { width: 10px; height: 5px; border-radius: 2px; background: var(--fo-line); }
.fo-rate i.on { background: var(--fo-accent); }

/* footer buttons */
#fo-go { background: var(--fo-accent) !important; color: var(--fo-accent-ink) !important; border: none !important;
  font-weight: 750; font-size: 16px; min-height: 50px; border-radius: 14px !important; min-width: 0 !important; }
#fo-go:hover { filter: brightness(1.08); }
#fo-stop { flex: 0 0 50px !important; min-width: 50px !important; max-width: 50px; min-height: 50px; border-radius: 14px !important; background: var(--fo-card) !important; border: 1px solid var(--fo-line) !important; }

/* ---------- canvas ---------- */
.fo-stage { flex: 1 1 auto !important; min-height: 0 !important; }
.fo-stage, .fo-stage > div, .fo-stage .image-container, .fo-stage .slider-wrap, .fo-stage .video-container { height: 100% !important; }
.fo-stage img, .fo-stage video { object-fit: contain !important; max-height: 100%; }
#fo-empty-wrap { flex: 1 1 auto !important; display: grid !important; place-items: center; padding: 20px; }
.fo-empty { text-align: center; color: var(--fo-dim); max-width: 380px; }
.fo-empty-icon { width: 64px; height: 64px; margin: 0 auto 16px; border-radius: 18px; display: grid; place-items: center; font-size: 28px;
  background: var(--fo-card); border: 1px solid var(--fo-line); color: var(--fo-accent); }
.fo-empty h2 { color: var(--fo-text); font-size: 22px; font-weight: 700; margin: 0 0 18px; letter-spacing: -.01em; }
.fo-empty ol { list-style: none; padding: 0; margin: 0; display: inline-flex; flex-direction: column; gap: 10px; text-align: left; }
.fo-empty li { display: flex; align-items: center; gap: 10px; font-size: 14px; }
.fo-empty li b { width: 24px; height: 24px; border-radius: 50%; display: grid; place-items: center; font-size: 12px; background: var(--fo-card); border: 1px solid var(--fo-line); color: var(--fo-text); flex: none; }
.fo-empty p { font-size: 12.5px; margin-top: 18px; }
.fo-kbd { background: var(--fo-accent); color: var(--fo-accent-ink); padding: 1px 8px; border-radius: 6px; font-weight: 700; }
#fo-progress { position: absolute; top: 14px; left: 14px; right: 14px; z-index: 4; }
.fo-run { background: rgba(19,19,21,.92); backdrop-filter: blur(8px); border: 1px solid var(--fo-line); border-radius: 14px; padding: 12px 14px; }
.fo-run-top { display: flex; justify-content: space-between; gap: 10px; font-size: 13px; margin-bottom: 8px; }
.fo-run-top span:last-child { color: var(--fo-dim); white-space: nowrap; }
.fo-bar { height: 6px; border-radius: 3px; background: var(--fo-line); overflow: hidden; }
.fo-bar span { display: block; height: 100%; background: var(--fo-accent); transition: width .2s; }
#fo-history { flex: none !important; height: 80px !important; overflow: hidden; }
#fo-history .icon-button-wrapper, #fo-history .icon-buttons { display: none !important; }
#fo-history .grid-container { grid-auto-flow: column; grid-template-columns: none !important; grid-auto-columns: 72px; overflow-x: auto; gap: 8px !important; padding: 0 !important; }
#fo-history .grid-wrap, #fo-history .grid-wrap.fixed-height { min-height: 0 !important; height: 80px !important; overflow: hidden !important; }
#fo-history .thumbnail-item { border-radius: 10px !important; height: 72px; }

/* ---------- library / models ---------- */
#fo-lib-page, #fo-models-page { height: calc(100dvh - var(--fo-top) - 48px); overflow-y: auto; gap: 14px; flex-wrap: nowrap !important; }
#fo-libfilter .wrap { display: flex !important; gap: 6px !important; }
#fo-libfilter label { padding: 8px 16px !important; }
#fo-lib .grid-container { grid-template-columns: repeat(auto-fill, minmax(180px, 1fr)) !important; gap: 10px !important; }
#fo-lib .grid-wrap.fixed-height { min-height: 0 !important; height: auto !important; max-height: none !important; }
.fo-models { display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 10px; }
.fo-model { background: var(--fo-panel); border: 1px solid var(--fo-line); border-radius: 16px; padding: 14px; display: grid; grid-template-columns: 1fr auto; gap: 4px 10px; align-items: center; }
.fo-model span { grid-column: 1; font-size: 12px; color: var(--fo-dim); line-height: 1.4; }
.fo-model em, .fo-model button { grid-row: 1 / span 2; grid-column: 2; font-style: normal; font-size: 12px; }
.fo-model em.ok { color: #3ddc84; } .fo-model em.busy { color: #ffb020; }
.fo-model button { background: var(--fo-accent); color: var(--fo-accent-ink); border: none; border-radius: 8px; padding: 6px 10px; font-weight: 700; cursor: pointer; }

/* ---------- medium windows: slimmer panel ---------- */
@media (max-width: 1100px) {
  #fo-panel { flex-basis: 340px !important; max-width: 340px; }
  .fo-vram { display: none; }
}

/* ---------- tablets and phones: one column, the page scrolls ---------- */
@media (max-width: 820px) {
  :root, .dark { --fo-gap: 10px; }
  .gradio-container.gradio-container { padding: 0 10px 88px !important; }
  #fo-top { gap: 8px; }
  #fo-status-wrap { display: none !important; }
  #fo-power { margin-left: auto !important; }
  #fo-burger { display: block !important; }
  #fo-nav { display: none !important; position: fixed !important; top: calc(var(--fo-top) + 6px); right: 14px; left: auto;
    width: 220px !important; z-index: 60; background: var(--fo-panel) !important; border: 1px solid var(--fo-line) !important;
    border-radius: 14px; padding: 6px !important; box-shadow: 0 16px 40px rgba(0,0,0,.6); }
  #fo-top.fo-menu #fo-nav { display: block !important; }
  #fo-nav .wrap { flex-direction: column !important; gap: 2px !important; }
  #fo-nav label { justify-content: flex-start !important; text-align: left; padding: 12px 14px !important; font-size: 15px; }
  #fo-main { height: auto; flex-direction: column !important; flex-wrap: nowrap !important; }
  #fo-panel { flex: 0 0 auto !important; max-width: none; width: 100%; height: auto; overflow: visible; }
  #fo-scroll { overflow: visible; }
  #fo-foot { position: fixed; left: 0; right: 0; bottom: 0; z-index: 20; border-radius: 0; padding: 10px !important;
    box-shadow: 0 -8px 24px rgba(0,0,0,.5); }
  #fo-canvas { flex: 0 0 auto !important; width: 100%; height: 70vh; min-height: 320px; }
  #fo-lib-page, #fo-models-page { height: auto; }
  #fo-lib .grid-container { grid-template-columns: repeat(2, minmax(0, 1fr)) !important; gap: 8px !important; }
}

/* ---------- real app additions ---------- */
/* Pages: Gradio tabs drive the pages; the header nav selects them, so hide the tab bar. */
#fo-pages { border: none !important; padding: 0 !important; background: transparent !important; }
#fo-pages > .tab-wrapper { display: none !important; }
#fo-pages > .tabitem { padding: 0 !important; border: none !important; background: transparent !important; }
#fo-pages > .tabitem:not(#fo-create-page) { height: calc(100dvh - var(--fo-top) - 48px); overflow-y: auto; padding: 4px 2px 24px !important; }

/* Numbered source faces, shown when there is a choice to make */
#fo-srcfaces { border: none !important; background: transparent !important; }
#fo-srcfaces .grid-container { grid-template-columns: repeat(auto-fill, minmax(56px, 64px)) !important; grid-template-rows: none !important; grid-auto-rows: auto !important; gap: 6px !important; padding: 0 !important; }
#fo-srcfaces, #fo-srcfaces > div, #fo-srcfaces .gallery-container, #fo-srcfaces .grid-wrap, #fo-srcfaces .grid-wrap.fixed-height {
  min-height: 0 !important; height: auto !important; max-height: none !important; overflow: visible !important; }
#fo-srcfaces .caption-label { left: 4px !important; bottom: 4px !important; padding: 1px 7px !important; font-weight: 700; }
#fo-srcfaces .thumbnail-item { border-radius: 10px !important; }
#fo-srcfaces .icon-button-wrapper, #fo-srcfaces .icon-buttons { display: none !important; }

/* Find people (GIF / video) */
#fo-scan { min-height: 40px; border-radius: 12px !important; background: var(--fo-card) !important; border: 1px solid var(--fo-line) !important; }
.fo-note { font-size: 12px; color: var(--fo-dim); line-height: 1.45; }
.fo-note.warn { color: #ffb020; }

/* Error / notice on the canvas */
#fo-error { position: absolute; left: 14px; right: 14px; bottom: 14px; z-index: 5; }
.fo-err { background: rgba(40,14,14,.95); border: 1px solid #5c2323; color: #ffd4d4; border-radius: 14px; padding: 12px 14px; font-size: 13px; line-height: 1.45; }
.fo-err b { color: #ff8a8a; }
.fo-err.info { background: rgba(19,19,21,.95); border-color: var(--fo-line); color: var(--fo-text); }

/* Shut-down confirmation */
#fo-confirm { position: fixed !important; top: calc(var(--fo-top) + 6px); right: 14px; width: min(340px, calc(100vw - 28px)) !important; z-index: 70;
  background: var(--fo-panel) !important; border: 1px solid var(--fo-line) !important; border-radius: 14px; padding: 14px !important; gap: 10px !important;
  box-shadow: 0 16px 40px rgba(0,0,0,.6); }
#fo-confirm .row { gap: 8px !important; flex-wrap: nowrap !important; }
#fo-confirm .row > * { flex: 1 1 0 !important; min-width: 0 !important; }
#fo-confirm-restart { background: var(--fo-accent) !important; color: var(--fo-accent-ink) !important; border: none !important; font-weight: 700 !important; }
#fo-confirm-yes { background: #c0392b !important; color: #fff !important; border: none !important; }
#fo-confirm-no { background: var(--fo-card) !important; border: 1px solid var(--fo-line) !important; }
.fo-bye { position: fixed; inset: 0; z-index: 90; display: grid; place-items: center; background: var(--fo-bg); text-align: center; padding: 24px; }
.fo-bye b { display: block; font-size: 22px; margin-bottom: 8px; }
.fo-bye span { color: var(--fo-dim); font-size: 14px; }

/* Preset save row */
.fo-preset-row { flex-wrap: nowrap !important; gap: 8px; align-items: flex-end !important; }
.fo-preset-row button { flex: 0 0 auto !important; min-width: 64px !important; }

/* ---------- Library, Models, Settings, Logs ---------- */
.fo-page > .column, .fo-page > div > .column { gap: 14px !important; }
.fo-page .block:not(.fo-up), .fo-page .form { background: transparent !important; box-shadow: none !important; }
.fo-page .form { border: none !important; }
.fo-page [data-testid="block-info"], .fo-page .info { font-size: 12px !important; color: var(--fo-dim) !important; line-height: 1.4 !important; }
.fo-page-head h1 { font-size: 22px; font-weight: 700; letter-spacing: -.01em; margin: 4px 0 4px; }
.fo-page-head p { font-size: 13px; color: var(--fo-dim); margin: 0; line-height: 1.45; max-width: 720px; }
.fo-sec-title { font-size: 12px; font-weight: 650; text-transform: uppercase; letter-spacing: .06em; margin: 4px 0 8px; }
.fo-sec-title:not(:first-child) { margin-top: 18px; }

/* toolbar row: segmented filter, a flexible middle, small buttons */
.fo-toolbar { align-items: center !important; gap: 10px !important; flex-wrap: wrap !important; padding: 10px !important;
  background: var(--fo-panel); border: 1px solid var(--fo-line); border-radius: 16px; }
.fo-toolbar > * { flex: 0 0 auto !important; min-width: 0 !important; width: auto !important; }
.fo-toolbar > .fo-toolbar-fill { flex: 1 1 160px !important; }
.fo-seg-inline .wrap { display: flex !important; gap: 4px !important; background: var(--fo-bg); padding: 4px; border-radius: 12px; border: 1px solid var(--fo-line); flex-wrap: nowrap !important; }
.fo-seg-inline label { margin: 0 !important; padding: 7px 14px !important; border-radius: 9px !important; border: none !important; background: transparent !important;
  box-shadow: none !important; font-weight: 600; font-size: 13px; color: var(--fo-dim) !important; justify-content: center !important; white-space: nowrap; }
.fo-seg-inline label input { display: none; }
.fo-seg-inline label span { margin: 0 !important; }
.fo-seg-inline label.selected { background: var(--fo-card) !important; color: var(--fo-text) !important; box-shadow: inset 0 0 0 1px var(--fo-line) !important; }
.fo-mini-dd { width: 92px !important; }
.fo-chips { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
.fo-chip b { color: var(--fo-text); font-weight: 700; margin-right: 3px; }
.fo-lv-warning b { color: #ffb020; } .fo-lv-error b { color: #ff6b6b; } .fo-lv-info b { color: #3ddc84; }

/* buttons */
.fo-btn { min-height: 36px !important; border-radius: 10px !important; background: var(--fo-card) !important; border: 1px solid var(--fo-line) !important;
  color: var(--fo-text) !important; font-weight: 600 !important; font-size: 13px !important; padding: 0 14px !important; box-shadow: none !important; }
.fo-btn:hover { border-color: #3a3a42 !important; filter: brightness(1.1); }
.fo-primary { background: var(--fo-accent) !important; color: var(--fo-accent-ink) !important; border-color: transparent !important; font-weight: 700 !important; }
.fo-danger { color: #ff8a8a !important; }
.fo-danger.fo-armed, .fo-armed { background: #c0392b !important; color: #fff !important; border-color: transparent !important; }
.fo-actions { gap: 8px !important; flex-wrap: wrap !important; }
.fo-actions > * { flex: 1 1 0 !important; min-width: 100px !important; }

/* two panels side by side; they stack on narrow screens */
.fo-split { gap: 14px !important; align-items: flex-start !important; flex-wrap: nowrap !important; }
.fo-card-col { flex-wrap: nowrap !important; background: var(--fo-panel) !important; border: 1px solid var(--fo-line) !important; border-radius: 18px !important; padding: 14px !important; gap: 12px !important; min-width: 0 !important; }
.fo-side { position: sticky; top: 0; }

/* library grid and detail */
#fo-lib .grid-container { grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)) !important; grid-auto-rows: auto !important; grid-template-rows: none !important; gap: 10px !important; padding: 0 !important; }
#fo-lib .grid-wrap, #fo-lib .grid-wrap.fixed-height, #fo-lib .gallery-container { min-height: 0 !important; height: auto !important; max-height: none !important; overflow: visible !important; padding: 0 !important; }
#fo-lib .thumbnail-item { border-radius: 12px !important; aspect-ratio: 1 / 1; }
#fo-lib .thumbnail-item.selected { box-shadow: 0 0 0 2px var(--fo-accent) !important; }
#fo-lib .caption-label { left: 6px !important; right: auto !important; bottom: 6px !important; font-size: 11px !important; padding: 2px 8px !important; border-radius: 6px !important; }
#fo-lib .icon-button-wrapper { display: none !important; }
.fo-lib-preview { border-radius: 12px !important; overflow: hidden; background: var(--fo-bg) !important; }
.fo-lib-preview img, .fo-lib-preview video { max-height: 320px; object-fit: contain !important; }
.fo-detail b { display: block; font-size: 14px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.fo-detail dl { display: grid; grid-template-columns: max-content 1fr; gap: 6px 14px; font-size: 13px; margin: 10px 0 0; }
.fo-detail dt { color: var(--fo-dim); }
.fo-detail dd { margin: 0; overflow-wrap: anywhere; }

/* models */
.fo-model em.todo { color: var(--fo-dim); text-align: right; max-width: 130px; }
.fo-model { background: var(--fo-card) !important; }
.fo-mono textarea, #fo-logbox textarea { font-family: "JetBrains Mono", ui-monospace, monospace !important; font-size: 12px !important; line-height: 1.5 !important;
  background: var(--fo-bg) !important; border: 1px solid var(--fo-line) !important; border-radius: 12px !important; }
.fo-md p { font-size: 13px; margin: 0 0 6px; }

/* settings */
.fo-setnav { position: sticky; top: 0; max-height: calc(100dvh - var(--fo-top) - 120px); overflow-y: auto; }
.fo-search input { background: var(--fo-card) !important; border: 1px solid var(--fo-line) !important; border-radius: 10px !important; min-height: 36px; }
#fo-setnav .wrap { display: flex !important; flex-direction: column !important; gap: 2px !important; }
#fo-setnav label { margin: 0 !important; padding: 8px 10px !important; border: none !important; background: transparent !important; box-shadow: none !important;
  border-radius: 9px !important; font-size: 13px; color: var(--fo-dim) !important; justify-content: flex-start !important; text-align: left; }
#fo-setnav label input { display: none; }
#fo-setnav label span { margin: 0 !important; }
#fo-setnav label.selected { background: var(--fo-card) !important; color: var(--fo-text) !important; }
.fo-setbar { position: sticky; top: 0; z-index: 4; align-items: center !important; gap: 10px !important; flex-wrap: nowrap !important;
  background: var(--fo-panel); padding-bottom: 10px; border-bottom: 1px solid var(--fo-line); }
.fo-setbar > * { flex: 0 0 auto !important; min-width: 0 !important; }
.fo-setbar > .fo-toolbar-fill { flex: 1 1 auto !important; }
.fo-setsec { gap: 16px !important; }
.fo-setbody:not(.fo-searching) .fo-setsec:not(.fo-on) { display: none !important; }
.fo-setbody.fo-searching .fo-setsec:not(.fo-hit) { display: none !important; }
.fo-setbody.fo-searching .fo-setsec .block.fo-miss { display: none !important; }
.fo-setbody.fo-searching .fo-setsec.fo-hit + .fo-setsec.fo-hit { border-top: 1px solid var(--fo-line); padding-top: 14px; }
.fo-pair { gap: 10px !important; flex-wrap: nowrap !important; }
.fo-pair > * { min-width: 0 !important; }

/* logs */
.fo-live { flex: 0 0 auto !important; }
#fo-logbox textarea { min-height: calc(100dvh - var(--fo-top) - 260px) !important; }

@media (max-width: 820px) {
  .fo-split { flex-direction: column !important; }
  .fo-split > * { width: 100% !important; }
  .fo-side, .fo-setnav, .fo-setbar { position: static; max-height: none; }
  .fo-toolbar > .fo-toolbar-fill { flex: 1 1 100% !important; order: 5; }
  .fo-seg-inline { width: 100% !important; }
  .fo-seg-inline .wrap { width: 100%; }
  .fo-seg-inline label { flex: 1 1 0; padding: 7px 6px !important; }
  #fo-setnav .wrap { flex-direction: row !important; flex-wrap: wrap !important; }
  .fo-setbar { flex-wrap: wrap !important; }
  #fo-lib .grid-container { grid-template-columns: repeat(2, minmax(0, 1fr)) !important; }
  #fo-logbox textarea { min-height: 50vh !important; }
  #fo-pages > .tabitem:not(#fo-create-page) { height: auto; overflow: visible; }
}
"""


def studio_theme() -> gr.themes.Base:
    return gr.themes.Base(
        primary_hue="lime",
        neutral_hue="zinc",
        radius_size="lg",
        font=[
            gr.themes.Font(f)
            for f in ("Inter", "ui-sans-serif", "system-ui", "sans-serif")
        ],
    ).set(
        body_background_fill_dark="#0a0a0b",
        block_background_fill_dark="#131315",
        background_fill_secondary_dark="#1b1b1e",
        border_color_primary_dark="#2a2a30",
        input_background_fill_dark="#1b1b1e",
        block_shadow="none",
        slider_color_dark="#d4ff3a",
        checkbox_background_color_selected_dark="#d4ff3a",
        checkbox_border_color_selected_dark="#d4ff3a",
    )
