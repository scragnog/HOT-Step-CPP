// Prevent a flash of the wrong theme: apply the dark class before any CSS loads.
// A file, not an inline script, so the CSP can keep script-src 'self'.
(function () {
  // Skin (docs/dev/skins.md): same early apply, so there is no flash. main.tsx drops it if it does not target the shell.
  try {
    var skin = localStorage.getItem('hs-skin');
    // No saved pick = skeuo, the default; 'none' is an explicit Default pick (Settings), so no skin.
    if (!skin) skin = 'skeuo';
    if (skin !== 'none' && /^[a-z][a-z0-9-]{1,31}$/.test(skin)) document.documentElement.setAttribute('data-skin', skin);
  } catch (e) { document.documentElement.setAttribute('data-skin', 'skeuo'); }
  try {
    var t = localStorage.getItem('hs-theme');
    if (t === 'light') return; // stay light
    // system follows the OS; without a matchMedia answer it stays dark, the default
    if (t === 'system' && window.matchMedia && !window.matchMedia('(prefers-color-scheme: dark)').matches) return;
    document.documentElement.classList.add('dark'); // default to dark
  } catch (e) { document.documentElement.classList.add('dark'); }
})();
