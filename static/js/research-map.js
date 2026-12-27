(() => {
  const fig = document.querySelector('.research-art');
  if (!fig) return;
  const graph = document.querySelector('#research-graph');
  const buttons = Array.from(fig.querySelectorAll('[data-select]'));
  const detail = document.querySelector('#map-detail');
  const link = document.querySelector('#map-link');
  const idle = detail.textContent;
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
  const topics = Object.fromEntries([...document.querySelectorAll('[data-evidence]')].map(card => {
    const item = card.querySelector('h3 a');
    return [card.dataset.evidence, {detail:card.dataset.detail, title:card.dataset.linkLabel, href:item.getAttribute('href')}];
  }));
  let selected = null, preview = null, timer, frame;
  function paint(topic, animate=false) {
    for(const node of graph.querySelectorAll('[data-topic]')) {
      node.classList.toggle('is-active', topic===node.dataset.topic);
      node.classList.toggle('is-muted', !!topic && node.dataset.topic!==topic);
    }
    for (const button of buttons) button.setAttribute('aria-pressed',String(selected===button.dataset.select));
    for (const card of document.querySelectorAll('[data-evidence]')) card.classList.toggle('is-active',topic===card.dataset.evidence);
    detail.parentElement.setAttribute('aria-live', preview ? 'off' : 'polite');
    if(topic) {
      detail.textContent=topics[topic].detail;
      link.textContent=topics[topic].title;
      link.setAttribute('href',topics[topic].href);
      link.hidden=false;
    } else {
      detail.textContent=idle;
      link.hidden=true;
      link.setAttribute('href','#');
    }
    if(animate && !reduced.matches) {
      clearTimeout(timer);
      cancelAnimationFrame(frame);
      graph.classList.remove('flow');
      frame = requestAnimationFrame(()=>{graph.classList.add('flow');timer=setTimeout(()=>graph.classList.remove('flow'),1800);});
    }
  }
  function select(topic) {
    selected=selected===topic?null:topic; preview=null; paint(selected,true);
  }
  for(const button of buttons) {
    button.addEventListener('click',()=>select(button.dataset.select));
    button.addEventListener('pointerenter',e=>{if(e.pointerType==='mouse'){preview=button.dataset.select;paint(preview,true);}});
    button.addEventListener('pointerleave',()=>{preview=null;paint(selected);});
  }
  for(const hit of graph.querySelectorAll('[data-hit]')) {
    hit.addEventListener('pointerenter',e=>{if(e.pointerType==='mouse'){preview=hit.dataset.hit;paint(preview,true);}});
    hit.addEventListener('pointerleave',()=>{preview=null;paint(selected);});
    hit.addEventListener('click',()=>select(hit.dataset.hit));
  }
  fig.addEventListener('keydown',e=>{if(e.key==='Escape'){selected=null;preview=null;paint(null);}});
  document.addEventListener('visibilitychange',()=>{if(document.hidden){clearTimeout(timer);graph.classList.remove('flow');}});
  paint(null);
  fig.querySelector('.map-controls').hidden = false;
  fig.classList.add('map-enabled');
})();
