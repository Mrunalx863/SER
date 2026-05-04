(function() {
    function injectBtn() {
        if (window.parent.document.getElementById('sidebar-toggle-btn')) return;
        var btn = window.parent.document.createElement('button');
        btn.id = 'sidebar-toggle-btn';
        btn.innerHTML = '&#9776;';
        btn.title = 'Toggle Sidebar';
        btn.style.cssText = 'position:fixed;top:12px;left:12px;z-index:9999999;background:#111920;border:1px solid #1a3a5c;border-radius:4px;color:#00d4d4;width:36px;height:36px;font-size:18px;cursor:pointer;display:flex;align-items:center;justify-content:center;';
        btn.onmouseenter = function(){ this.style.background='#1a3a5c'; this.style.borderColor='#00d4d4'; };
        btn.onmouseleave = function(){ this.style.background='#111920'; this.style.borderColor='#1a3a5c'; };
        btn.onclick = function() {
            var btns = window.parent.document.querySelectorAll('[data-testid="stSidebarCollapseButton"] button, [data-testid="stSidebarCollapsedControl"] button');
            if (btns.length > 0) { btns[0].click(); return; }
            var sidebar = window.parent.document.querySelector('[data-testid="stSidebar"]');
            if (sidebar) { sidebar.style.display = sidebar.style.display === 'none' ? '' : 'none'; }
        };
        window.parent.document.body.appendChild(btn);
    }
    injectBtn();
    setInterval(injectBtn, 500);
})();