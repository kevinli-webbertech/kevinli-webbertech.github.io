(function () {
  'use strict';
  var COOKIE = 'nebula_subscribed=true';
  var SUBSCRIBE_URL = 'https://www.youtube.com/@nebulamedia-u8b?sub_confirmation=1';
  var PROMPT_INTERVAL_MS = 30000;
  var MAX_PROMPTS = 3;
  var promptsShown = 0;
  var pendingUrl = null;

  function isSubscribed() {
    return document.cookie.split('; ').indexOf(COOKIE) !== -1;
  }
  function setSubscribed() {
    document.cookie = COOKIE + '; path=/; max-age=' + (60 * 60 * 24 * 30) + '; SameSite=Lax';
  }
  function ensureDialog() {
    var dialog = document.getElementById('subscribe-gate-dialog');
    if (dialog) return dialog;
    dialog = document.createElement('dialog');
    dialog.id = 'subscribe-gate-dialog';
    dialog.setAttribute('aria-labelledby', 'subscribe-gate-title');
    dialog.innerHTML =
      '<h2 id="subscribe-gate-title">Subscribe to Nebula Media on YouTube</h2>' +
      '<p>Please take a few seconds to subscribe and click the bell icon for AI technology updates and financial research. Then continue to your article.</p>' +
      '<p><a id="subscribe-gate-link" href="' + SUBSCRIBE_URL + '" target="_blank" rel="noopener noreferrer">Subscribe on YouTube</a></p>' +
      '<p><button type="button" id="subscribe-gate-continue">I\'ve subscribed, continue</button> ' +
      '<button type="button" id="subscribe-gate-skip">Continue without subscribing</button></p>';
    document.body.appendChild(dialog);
    dialog.querySelector('#subscribe-gate-continue').addEventListener('click', function () {
      setSubscribed();
      dialog.close();
      if (pendingUrl) window.location.href = pendingUrl;
    });
    dialog.querySelector('#subscribe-gate-skip').addEventListener('click', function () {
      dialog.close();
      if (pendingUrl) window.location.href = pendingUrl;
      pendingUrl = null;
    });
    return dialog;
  }
  function prompt(url) {
    if (isSubscribed() || promptsShown >= MAX_PROMPTS) return false;
    promptsShown += 1;
    pendingUrl = url || null;
    var dialog = ensureDialog();
    if (!dialog.open) dialog.showModal();
    return true;
  }
  function init() {
    document.addEventListener('click', function (event) {
      var link = event.target.closest ? event.target.closest('a[href]') : null;
      if (!link || isSubscribed()) return;
      var href = link.getAttribute('href') || '';
      // Gate article links only, not nav, YouTube, or in-page anchors.
      if (href.indexOf('blog/html/investment/') === -1) return;
      event.preventDefault();
      prompt(link.href);
    });
    if (!isSubscribed()) {
      var timer = setInterval(function () {
        if (isSubscribed() || promptsShown >= MAX_PROMPTS) { clearInterval(timer); return; }
        prompt(null);
      }, PROMPT_INTERVAL_MS);
    }
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
}());
