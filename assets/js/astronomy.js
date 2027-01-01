// The full-picture window, and the Catalog's search and filters.
{
  const $ = id => document.getElementById(id);
  const shots = JSON.parse($('shots').textContent);
  const win = $('window');
  let list = [], at = 0;

  const pairs = (into, rows) => into.replaceChildren(...rows.map(({ label, value }) => {
    const row = document.createElement('div'), dt = document.createElement('dt'), dd = document.createElement('dd');
    dt.textContent = label;
    dd.textContent = value;
    row.append(dt, dd);
    return row;
  }));

  const show = () => {
    const shot = list[at];
    let picture;
    if (shot.src) {
      picture = new Image();
      picture.src = shot.src;
      picture.alt = shot.title;
    } else {
      picture = document.createElement('p');
      picture.textContent = 'Not photographed yet';
    }
    $('w-shot').replaceChildren(picture);
    $('w-title').textContent = shot.title;
    $('w-note').textContent = shot.note || '';
    $('w-note').hidden = !shot.note;
    pairs($('w-facts'), shot.facts || []);
    $('w-facts').hidden = !shot.facts;
    pairs($('w-rows'), shot.details || []);
    $('w-tech').hidden = !shot.details;
    $('w-link').hidden = !shot.link;
    if (shot.link) $('w-link').href = shot.link;
    $('w-prev').hidden = $('w-next').hidden = list.length < 2;
    win.scrollTop = 0;
  };

  const step = by => { at = (at + by + list.length) % list.length; show(); };
  $('w-prev').onclick = () => step(-1);
  $('w-next').onclick = () => step(1);
  $('w-close').onclick = () => win.close();
  win.onclick = e => { if (e.target === win) win.close(); };
  win.onkeydown = e => {
    if (e.key === 'ArrowLeft') step(-1);
    if (e.key === 'ArrowRight') step(1);
  };

  // Anything with data-list and data-at opens the window. Next and Previous skip whatever the filters hide.
  const openers = [...document.querySelectorAll('[data-list]')];
  for (const el of openers) el.addEventListener('click', e => {
    if (e.metaKey || e.ctrlKey || e.shiftKey) return;
    e.preventDefault();
    const shown = openers.filter(o => o.dataset.list === el.dataset.list && !o.closest('[hidden]'));
    list = shown.map(o => shots[o.dataset.list][o.dataset.at]);
    at = shown.indexOf(el);
    show();
    win.showModal();
  });

  // Catalog
  const form = $('filters');
  if (form) {
    const cells = [...document.querySelectorAll('.cells li')];
    const filter = () => {
      const { q, status, month, framing } = Object.fromEntries([...new FormData(form)].map(([k, v]) => [k, v.trim().toLowerCase()]));
      const exact = /^m\d+$/.test(q);
      let count = 0;
      for (const li of cells) {
        const d = li.dataset;
        const ok = (!q || (exact ? d.id === q : d.find.includes(q)))
          && (!status || d.status === status) && (!month || d.month === month) && (!framing || d.framing === framing);
        li.hidden = !ok;
        count += ok;
      }
      for (const s of document.querySelectorAll('.catalog section')) s.hidden = !s.querySelector('li:not([hidden])');
      $('found').textContent = !(q || status || month || framing) ? ''
        : count ? `Showing ${count} of ${cells.length}` : 'Nothing matches. Try a different search or filter.';
    };
    form.addEventListener('input', filter);
    form.addEventListener('submit', e => e.preventDefault());
    filter();
  }
}
