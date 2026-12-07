(function () {
    var T = window.T || function (s) { return s; };
    function init(root) {
        var input = root.querySelector('.loc-search-input');
        var list = root.querySelector('.loc-search-list');
        var status = root.querySelector('.loc-search-status');
        var gps = root.querySelector('.loc-search-gps');
        // Looked up on use, not at init: on some pages these inputs sit below this widget in the DOM.
        var latEl = { get value() { var e = document.querySelector(root.dataset.lat); return e ? e.value : ''; },
                      set value(v) { var e = document.querySelector(root.dataset.lat); if (e) e.value = v; } };
        var lngEl = { get value() { var e = document.querySelector(root.dataset.lng); return e ? e.value : ''; },
                      set value(v) { var e = document.querySelector(root.dataset.lng); if (e) e.value = v; } };
        var clearOnType = root.dataset.clearOnType === '1';
        var autoSubmit = root.dataset.autosubmit === '1';
        var items = [], active = -1, timer = null, controller = null;

        function setStatus(msg, isError) {
            status.textContent = msg || '';
            status.className = 'loc-search-status small mt-1 ' + (isError ? 'text-danger' : 'text-muted');
        }

        function close() {
            list.hidden = true;
            input.setAttribute('aria-expanded', 'false');
            active = -1;
        }

        function highlight(i) {
            var rows = list.querySelectorAll('li');
            rows.forEach(function (r, idx) { r.classList.toggle('active', idx === i); });
            active = i;
            if (rows[i]) rows[i].scrollIntoView({ block: 'nearest' });
        }

        function choose(item) {
            input.value = item.state ? item.name + ', ' + item.state : item.name;
            if (latEl) latEl.value = Number(item.lat).toFixed(6);
            if (lngEl) lngEl.value = Number(item.lng).toFixed(6);
            close();
            setStatus('');
            root.dispatchEvent(new CustomEvent('location-selected', { bubbles: true, detail: item }));
            if (autoSubmit && root.closest('form')) root.closest('form').requestSubmit();
        }

        function render(results) {
            items = results;
            list.innerHTML = '';
            results.forEach(function (item, idx) {
                var li = document.createElement('li');
                li.className = 'list-group-item list-group-item-action py-2';
                li.setAttribute('role', 'option');
                var name = document.createElement('div');
                name.className = 'fw-semibold';
                name.textContent = item.name;
                var meta = document.createElement('div');
                meta.className = 'small text-muted';
                var where = [item.district, item.state].filter(Boolean).join(', ');
                meta.textContent = item.kind + (where ? ' · ' + where : '');
                li.appendChild(name);
                li.appendChild(meta);
                li.addEventListener('mousedown', function (e) { e.preventDefault(); choose(item); });
                li.addEventListener('mousemove', function () { highlight(idx); });
                list.appendChild(li);
            });
            list.hidden = results.length === 0;
            input.setAttribute('aria-expanded', results.length ? 'true' : 'false');
            active = -1;
        }

        function search(q) {
            if (controller) controller.abort();
            controller = new AbortController();
            setStatus(T('Searching…'));
            fetch('/api/places?q=' + encodeURIComponent(q), { signal: controller.signal, credentials: 'same-origin' })
                .then(function (res) { if (!res.ok) throw new Error('bad status'); return res.json(); })
                .then(function (data) {
                    render(data.results || []);
                    if ((data.results || []).length) setStatus('');
                    else setStatus(T('No matching place. Check the spelling, try a nearby town, or use the map.'), true);
                })
                .catch(function (err) {
                    if (err.name === 'AbortError') return;
                    render([]);
                    setStatus(T('Place search is unavailable right now. You can still use the map.'), true);
                });
        }

        input.addEventListener('input', function () {
            if (clearOnType) {
                if (latEl) latEl.value = '';
                if (lngEl) lngEl.value = '';
            }
            clearTimeout(timer);
            var q = input.value.trim();
            if (q.length < 2) { render([]); setStatus(''); return; }
            // Names in an Indian script are looked up only on Enter (the map service that
            // knows them does not allow search-as-you-type).
            if (!/[A-Za-z]/.test(q)) { render([]); setStatus(T('Press Enter to search')); return; }
            timer = setTimeout(function () { search(q); }, 300);
        });

        input.addEventListener('keydown', function (e) {
            var q = input.value.trim();
            if (e.key === 'Enter' && list.hidden && q.length >= 2 && !/[A-Za-z]/.test(q)) {
                e.preventDefault();
                search(q);
                return;
            }
            if (list.hidden) return;
            if (e.key === 'ArrowDown') { e.preventDefault(); highlight(Math.min(active + 1, items.length - 1)); }
            else if (e.key === 'ArrowUp') { e.preventDefault(); highlight(Math.max(active - 1, 0)); }
            else if (e.key === 'Enter' && active >= 0) { e.preventDefault(); choose(items[active]); }
            else if (e.key === 'Escape') { close(); }
        });

        input.addEventListener('blur', function () { setTimeout(close, 120); });
        input.addEventListener('focus', function () { if (items.length) list.hidden = false; });

        if (gps) {
            gps.addEventListener('click', function () {
                if (!navigator.geolocation) { setStatus(T('Your browser cannot share its location.'), true); return; }
                setStatus(T('Finding your location…'));
                navigator.geolocation.getCurrentPosition(function (pos) {
                    choose({ name: T('My current location'), kind: 'GPS', state: '', district: '',
                             lat: pos.coords.latitude, lng: pos.coords.longitude });
                }, function () {
                    setStatus(T('Location permission was denied. Type a place name instead.'), true);
                }, { timeout: 10000 });
            });
        }
    }

    document.querySelectorAll('.loc-search').forEach(init);

    window.locSearchSetText = function (text) {
        document.querySelectorAll('.loc-search-input').forEach(function (i) { i.value = text; });
    };
})();
