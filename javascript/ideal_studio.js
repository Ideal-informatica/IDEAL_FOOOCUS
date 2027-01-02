() => {
    // Native Gradio callbacks run with queue=False. Poll only after the previous
    // response arrives; no separate tunnel, HTTP API, or background GPU work.
    if (window.__idealStudioCleanup) window.__idealStudioCleanup();
    let interval = null, observer = null, resize = null, footer = null, nav = null;
    let pending = null, restored = false, restoreAt = 0, disposed = false;
    let transport = null, expanded = false, lastRevision = null, lastResponse = 0;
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
        if (footer && spacer) {
            const height = Math.ceil(footer.getBoundingClientRect().height + 12) + "px";
            if (spacer.style.height !== height) spacer.style.height = height;
        }
    }
    // Patch attributes and text in place. Keep the scroll position, details
    // container, and unchanged meters instead of replacing their HTML every tick.
    function patchNode(target, source) {
        if (target.nodeType !== source.nodeType || target.nodeName !== source.nodeName) {
            target.replaceWith(source.cloneNode(true));
            return;
        }
        if (target.nodeType === Node.TEXT_NODE) {
            if (target.nodeValue !== source.nodeValue) target.nodeValue = source.nodeValue;
            return;
        }
        if (target.nodeType !== Node.ELEMENT_NODE) return;
        for (const attr of [...target.attributes]) {
            if (!source.hasAttribute(attr.name)) target.removeAttribute(attr.name);
        }
        for (const attr of source.attributes) {
            if (target.getAttribute(attr.name) !== attr.value) target.setAttribute(attr.name, attr.value);
        }
        const children = [...source.childNodes];
        if (children.length && children.every(node => node.nodeType === Node.ELEMENT_NODE && node.dataset.idealKey)) {
            const old = new Map([...target.children].map(node => [node.dataset.idealKey, node]));
            for (let i = 0; i < children.length; i++) {
                const child = children[i];
                const match = old.get(child.dataset.idealKey);
                const item = match || child.cloneNode(true);
                if (match) patchNode(match, child);
                if (target.children[i] !== item) target.insertBefore(item, target.children[i] || null);
                old.delete(child.dataset.idealKey);
            }
            for (const node of old.values()) node.remove();
            return;
        }
        for (let i = 0; i < children.length; i++) {
            if (target.childNodes[i]) patchNode(target.childNodes[i], children[i]);
            else target.appendChild(children[i].cloneNode(true));
        }
        while (target.childNodes.length > children.length) target.lastChild.remove();
    }
    function statusChanged() {
        const snapshot = transport?.querySelector("[data-ideal-revision]");
        const view = root().querySelector("#ideal-monitor-html [data-ideal-revision]");
        if (!snapshot || !view) return;
        const revision = snapshot.dataset.idealRevision;
        if (view.dataset.idealRevision !== revision) {
            // Match distinct top-level regions so an inserted progress/alert
            // never destroys the expanded details panel.
            const scroll = footer?.scrollTop || 0;
            const old = [...view.children];
            const regions = [...snapshot.children];
            for (let i = 0; i < regions.length; i++) {
                const source = regions[i];
                const target = old.find(node => node.className === source.className);
                if (target) {
                    patchNode(target, source);
                    if (view.children[i] !== target) view.insertBefore(target, view.children[i] || null);
                } else view.insertBefore(source.cloneNode(true), view.children[i] || null);
            }
            for (const node of old) {
                if (!regions.some(source => source.className === node.className)) node.remove();
            }
            view.dataset.idealRevision = revision;
            view.dataset.idealQueue = snapshot.dataset.idealQueue;
            if (footer && footer.scrollTop !== scroll) footer.scrollTop = scroll;
        }
        if (revision !== lastRevision) {
            lastRevision = revision;
            lastResponse = Date.now();
        }
        if (pending && revision !== pending.revision) pending = null;
        footer?.classList.toggle("ideal-connection-stale", !!lastResponse && Date.now() - lastResponse > 10000);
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
            transport = null;
            footer.classList.toggle("ideal-expanded", expanded);
            if (typeof ResizeObserver !== "undefined") {
                resize = new ResizeObserver(syncHeight);
                resize.observe(footer);
            }
            syncHeight();
        }
        const currentTransport = root().querySelector("#ideal-monitor-transport");
        if (currentTransport && currentTransport !== transport) {
            observer?.disconnect();
            transport = currentTransport;
            observer = new MutationObserver(statusChanged);
            observer.observe(transport, {subtree: true, childList: true, attributes: true, characterData: true});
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
        // A failed transport may be retried after 10 seconds. Server-side
        // sampling is cached, so repeated browser clicks are inexpensive.
        if (pending && Date.now() - pending.time < 10000) return;
        const refresh = button("ideal-refresh");
        if (!refresh || refresh.disabled) return;
        pending = {time: Date.now(), revision: transport?.querySelector("[data-ideal-revision]")?.dataset.idealRevision};
        refresh.click();
    }
    function toggle(event) {
        if (!event.target.closest("#ideal-details-toggle")) return;
        expanded = !expanded;
        footer?.classList.toggle("ideal-expanded", expanded);
        button("ideal-details-toggle")?.setAttribute("aria-expanded", String(expanded));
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
    interval = setInterval(tick, 1000);
    // Gradio's load event may run before all components are mounted.
    setTimeout(tick, 500);
    return [];
}
