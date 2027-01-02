() => {
    // Native Gradio callbacks run with queue=False. Poll only after the previous
    // response arrives; no separate tunnel, HTTP API, or background GPU work.
    if (window.__idealStudioCleanup) window.__idealStudioCleanup();
    let interval = null, observer = null, resize = null, footer = null, nav = null;
    let pending = null, restored = false, restoreAt = 0, disposed = false;
    const key = "ideal-fooocus-top-tab";
    function root() {
        const app = document.querySelector("gradio-app");
        return app ? (app.shadowRoot || app) : document;
    }
    function navButtons() {
        return [...(root().querySelector("#ideal-tabs > .tab-nav")?.querySelectorAll(":scope > button") || [])];
    }
    function button(id) {
        const node = root().querySelector("#" + id);
        return node?.matches("button") ? node : node?.querySelector("button");
    }
    function readSaved() {
        try { return localStorage.getItem(key); } catch (_) { return null; }
    }
    function writeSaved(index) {
        try { localStorage.setItem(key, String(index)); } catch (_) {}
    }
    function syncHeight() {
        const spacer = root().querySelector("#ideal-footer-spacer");
        if (footer && spacer) spacer.style.height = Math.ceil(footer.getBoundingClientRect().height + 12) + "px";
    }
    function statusChanged() {
        const snapshot = root().querySelector("#ideal-monitor-html [data-ideal-revision]");
        if (!snapshot) return;
        if (pending && snapshot.dataset.idealRevision !== pending.revision) pending = null;
        const queue = navButtons()[1];
        if (queue) queue.dataset.idealQueue = snapshot.dataset.idealQueue || "";
        syncHeight();
    }
    function onNav(event) {
        const target = event.target.closest("button");
        const index = navButtons().indexOf(target);
        if (index >= 0 && restored && Date.now() >= restoreAt) writeSaved(index);
    }
    function tick() {
        if (disposed) return;
        const currentFooter = root().querySelector("#ideal-statusbar");
        if (!currentFooter) return;
        if (footer !== currentFooter) {
            observer?.disconnect(); resize?.disconnect();
            footer = currentFooter;
            observer = new MutationObserver(statusChanged);
            observer.observe(footer, {subtree: true, childList: true});
            if (typeof ResizeObserver !== "undefined") {
                resize = new ResizeObserver(syncHeight);
                resize.observe(footer);
            }
            syncHeight();
        }
        const currentNav = root().querySelector("#ideal-tabs > .tab-nav");
        if (currentNav && currentNav !== nav) {
            nav?.removeEventListener("click", onNav);
            nav = currentNav;
            nav.addEventListener("click", onNav);
        }
        if (!restored && navButtons().length >= 6) {
            const stored = readSaved(), index = Number(stored);
            if (stored !== null && Number.isInteger(index) && index >= 0 && index < navButtons().length) {
                restoreAt = Date.now() + 500;
                navButtons()[index].click();
            }
            restored = true;
        }
        statusChanged();
        if (document.hidden) return;
        // A failed transport may be retried after 30 seconds. Server-side
        // sampling is cached, so repeated browser clicks are inexpensive.
        if (pending && Date.now() - pending.time < 30000) return;
        const refresh = button("ideal-refresh");
        if (!refresh || refresh.disabled) return;
        pending = {time: Date.now(), revision: root().querySelector("#ideal-monitor-html [data-ideal-revision]")?.dataset.idealRevision};
        refresh.click();
    }
    function toggle(event) {
        if (!event.target.closest("#ideal-details-toggle")) return;
        footer?.classList.toggle("ideal-expanded");
        button("ideal-details-toggle")?.setAttribute("aria-expanded", String(!!footer?.classList.contains("ideal-expanded")));
        syncHeight();
    }
    function cleanup() {
        disposed = true;
        clearInterval(interval); observer?.disconnect(); resize?.disconnect();
        nav?.removeEventListener("click", onNav);
        document.removeEventListener("visibilitychange", tick);
        root().removeEventListener("click", toggle);
    }
    window.__idealStudioCleanup = cleanup;
    root().addEventListener("click", toggle);
    document.addEventListener("visibilitychange", tick);
    interval = setInterval(tick, 5000);
    // Gradio's load event may run before all components are mounted.
    setTimeout(tick, 500);
    return [];
}
