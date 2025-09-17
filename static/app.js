const chat = document.getElementById('chat');
const q = document.getElementById('q');
const sendBtn = document.getElementById('sendBtn');
const clearBtn = document.getElementById('clearBtn');
const debugToggle = document.getElementById('debugToggle');

function appendMsg(role, contentHTML) {
  const div = document.createElement('div');
  div.className = `msg ${role === 'คุณ' ? 'user' : 'bot'}`;
  div.innerHTML = `<div class="role">${role}</div><div class="content">${contentHTML}</div>`;
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
}

async function ask(text) {
  const debug = debugToggle.checked ? 1 : 0;
  const url = `/api/ask?q=${encodeURIComponent(text)}&debug=${debug}`;
  const res = await fetch(url);
  if (!res.ok) {
    const t = await res.text();
    throw new Error(`API ${res.status}: ${t}`);
  }
  return res.json();
}

async function onSend() {
  const text = q.value.trim();
  if (!text) return;
  appendMsg('คุณ', escapeHTML(text));
  q.value = ''; q.focus();

  appendMsg('บอท', '…กำลังคิดคำตอบ');
  const thinking = chat.lastChild;

  try {
    const data = await ask(text);
    let html = escapeHTML(data.answer || '(ไม่มีคำตอบ)');
    if (Array.isArray(data.context) && data.context.length && debugToggle.checked) {
      const ctx = data.context.map(c =>
        `- [${c.source}] score=${Number(c.score || 0).toFixed(3)}\n${(c.text || '').slice(0,500)}`
      ).join('\n\n');
      html += `<details class="ctx"><summary>Context Used</summary><pre>${escapeHTML(ctx)}</pre></details>`;
    }
    thinking.querySelector('.content').innerHTML = html;
  } catch (e) {
    thinking.querySelector('.content').innerHTML = `<span style="color:#f99">เกิดข้อผิดพลาด:</span> ${escapeHTML(e.message)}`;
  }
}

function escapeHTML(s) {
  return s.replace(/[&<>'"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;',"'":'&#39;','"':'&quot;'}[c]));
}

sendBtn.addEventListener('click', onSend);
q.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); onSend(); }
});
clearBtn.addEventListener('click', () => { chat.innerHTML = ''; q.focus(); });

// ทักทายครั้งแรก
appendMsg('บอท', 'สวัสดีค่ะ/ครับ 👋 ลองถามเรื่องมหาวิทยาลัยแม่ฟ้าหลวงได้เลย เช่น “มหาวิทยาลัยแม่ฟ้าหลวงก่อตั้งเมื่อปีไหน”');
