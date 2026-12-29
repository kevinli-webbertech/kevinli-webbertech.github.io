/*
 * Subscribe blur gate for Nebula Research article pages.
 *
 * Blurs the article <main> content until the reader confirms they have
 * subscribed to the Nebula Media / Kevin 牛熊茶馆 YouTube channel.
 * There is intentionally NO skip / "continue without subscribing" bypass:
 * the owner asked for the blur to stay until he says to unblock it
 * (remove this script tag from the pages, or delete this file, to unblock).
 *
 * Honor system: the site cannot verify a real YouTube subscription.
 * Clicking "I've subscribed, unlock" sets the same 30-day
 * nebula_subscribed=true cookie used by js/subscribe-gate.js.
 */
(function () {
  'use strict';

  var COOKIE = 'nebula_subscribed=true';
  var SUBSCRIBE_URL = 'https://www.youtube.com/@nebulamedia-u8b?sub_confirmation=1';
  var CHANNEL_URL = 'https://www.youtube.com/@nebulamedia-u8b';

  function isSubscribed() {
    return document.cookie.split('; ').indexOf(COOKIE) !== -1;
  }
  function setSubscribed() {
    document.cookie = COOKIE + '; path=/; max-age=' + (60 * 60 * 24 * 30) + '; SameSite=Lax';
  }
  if (isSubscribed()) return;

  var lang = (document.documentElement.lang || '').toLowerCase();
  var isEnglish = lang.indexOf('en') === 0 || /_EN\.html?$/i.test(window.location.pathname);
  var t = isEnglish
    ? {
        title: 'Subscribe to unlock this article',
        body: 'Please subscribe to Nebula Media / Kevin TeaHouse on YouTube and watch our videos to unlock this article. Your subscription supports free financial research.',
        subscribe: 'Subscribe on YouTube',
        watch: 'Watch our videos',
        unlock: "I've subscribed, unlock"
      }
    : {
        title: '订阅后解锁本文',
        body: '请订阅 YouTube 频道 Nebula Media / Kevin 牛熊茶馆，并观看我们的视频，即可解锁本文。您的订阅是对免费金融研究的最大支持。',
        subscribe: '去 YouTube 订阅',
        watch: '观看我们的视频',
        unlock: '我已订阅，解锁'
      };

  function apply() {
    if (document.getElementById('subscribe-blur-overlay')) return;
    var main = document.querySelector('main') || document.body;

    var style = document.createElement('style');
    style.id = 'subscribe-blur-style';
    style.textContent =
      '.subscribe-blur-content{filter:blur(8px);-webkit-filter:blur(8px);user-select:none;-webkit-user-select:none;pointer-events:none;}' +
      'html.subscribe-blur-locked,body.subscribe-blur-locked{overflow:hidden;}' +
      '#subscribe-blur-overlay{position:fixed;inset:0;z-index:99999;display:flex;align-items:center;justify-content:center;padding:1rem;background:rgba(20,30,45,.45);box-sizing:border-box;}' +
      '#subscribe-blur-card{background:#fff;color:#1c2733;max-width:26rem;width:100%;border-radius:14px;padding:1.6rem 1.5rem;text-align:center;box-shadow:0 18px 50px rgba(0,0,0,.35);font:16px/1.55 system-ui,-apple-system,"Segoe UI","Microsoft YaHei",sans-serif;box-sizing:border-box;}' +
      '#subscribe-blur-card h2{margin:0 0 .6rem;font-size:1.35rem;line-height:1.3;}' +
      '#subscribe-blur-card p{margin:0 0 1.1rem;}' +
      '#subscribe-blur-card .sb-btn{display:block;margin:.55rem 0;padding:.75rem 1rem;border-radius:9px;font-weight:700;text-decoration:none;cursor:pointer;border:0;width:100%;box-sizing:border-box;font-size:1rem;}' +
      '#subscribe-blur-card .sb-subscribe{background:#c00;color:#fff;}' +
      '#subscribe-blur-card .sb-watch{background:#eef3f8;color:#174f85;}' +
      '#subscribe-blur-card .sb-unlock{background:#174f85;color:#fff;}' +
      '#subscribe-blur-card .sb-btn:focus-visible{outline:3px solid #f5b301;outline-offset:2px;}';
    document.head.appendChild(style);

    main.classList.add('subscribe-blur-content');
    main.setAttribute('aria-hidden', 'true');
    document.documentElement.classList.add('subscribe-blur-locked');
    document.body.classList.add('subscribe-blur-locked');

    var overlay = document.createElement('div');
    overlay.id = 'subscribe-blur-overlay';
    overlay.innerHTML =
      '<div id="subscribe-blur-card" role="dialog" aria-modal="true" aria-labelledby="subscribe-blur-title">' +
      '<h2 id="subscribe-blur-title"></h2><p id="subscribe-blur-body"></p>' +
      '<a class="sb-btn sb-subscribe" target="_blank" rel="noopener noreferrer"></a>' +
      '<a class="sb-btn sb-watch" target="_blank" rel="noopener noreferrer"></a>' +
      '<button type="button" class="sb-btn sb-unlock"></button>' +
      '</div>';
    overlay.querySelector('#subscribe-blur-title').textContent = t.title;
    overlay.querySelector('#subscribe-blur-body').textContent = t.body;
    var sub = overlay.querySelector('.sb-subscribe');
    sub.textContent = t.subscribe;
    sub.href = SUBSCRIBE_URL;
    var watch = overlay.querySelector('.sb-watch');
    watch.textContent = t.watch;
    watch.href = CHANNEL_URL;
    var unlock = overlay.querySelector('.sb-unlock');
    unlock.textContent = t.unlock;
    unlock.addEventListener('click', function () {
      setSubscribed();
      main.classList.remove('subscribe-blur-content');
      main.removeAttribute('aria-hidden');
      document.documentElement.classList.remove('subscribe-blur-locked');
      document.body.classList.remove('subscribe-blur-locked');
      overlay.remove();
      style.remove();
    });
    document.body.appendChild(overlay);
    sub.focus();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', apply);
  } else {
    apply();
  }
})();
