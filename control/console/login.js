'use strict';
document.getElementById('login').addEventListener('submit', async event => {
  event.preventDefault();
  const error = document.getElementById('login-error');
  error.hidden = true;
  const response = await fetch('/api/login', {method:'POST', headers:{'Content-Type':'application/json'},
    body:JSON.stringify({key:document.getElementById('key').value})});
  if (response.ok) { location.reload(); return; }
  error.textContent = (await response.json()).error || '登录失败';
  error.hidden = false;
});
