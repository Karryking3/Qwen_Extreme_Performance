'use strict';

// Keep the charts usable in a downloaded copy of the site as well as on Pages.
// Each series from gbsa-prefill.csv lists core_ms, then combined_ms in chunk order.
const profile = {
  "C8": {
    "CANN": [
      [20.261539, 31.689959, 37.291264, 40.720426, 46.123565, 50.495584, 58.198898, 62.842423, 69.152027, 74.988495, 78.724011, 85.539963, 90.720579, 97.704657, 100.719014, 105.406628],
      [25.777967, 37.323702, 43.072116, 46.391645, 51.821755, 56.199117, 63.911098, 68.60449, 74.891293, 80.665057, 84.412569, 91.260057, 96.410337, 103.461256, 106.462257, 111.134963]
    ],
    "DirectELF": [
      [22.949659, 30.647058, 33.724145, 34.846709, 35.700433, 36.272698, 38.0559, 37.800199, 38.730697, 39.798671, 39.851719, 40.297976, 41.311253, 43.886734, 44.098552, 44.441496],
      [24.901258, 32.873427, 36.20127, 37.486081, 38.386868, 38.984448, 40.866662, 40.558344, 41.553838, 42.690467, 42.791186, 43.256395, 44.343819, 46.997706, 47.244426, 47.638992]
    ]
  },
  "C4": {
    "CANN": [
      [23.150371, 37.454419, 44.492049, 48.563332, 51.143905, 53.004668, 55.317562, 56.530437, 58.685719, 59.398186, 59.347579, 60.382731, 63.456838, 65.67033, 66.762864, 69.759824],
      [28.851939, 43.18828, 50.290533, 54.362771, 56.968959, 58.817127, 61.179269, 62.366977, 64.544595, 65.252672, 65.227997, 66.257883, 69.326736, 71.517543, 72.659408, 75.622868]
    ],
    "DirectELF": [
      [21.813796, 30.729028, 33.95817, 35.179942, 36.151751, 36.96091, 37.754932, 38.041171, 38.205192, 38.683945, 38.61003, 39.155669, 39.05485, 39.503507, 39.729009, 40.642806],
      [23.729278, 33.132259, 36.614397, 37.845797, 38.931063, 39.779142, 40.647054, 41.035468, 41.176847, 41.787333, 41.703059, 42.331531, 42.224093, 42.748069, 43.025087, 43.965722]
    ]
  }
};

const el = id => document.getElementById(id);
function selectButton(group, selected) {
  for (const button of group.querySelectorAll('button')) {
    button.setAttribute('aria-pressed', button === selected);
  }
}
function connect(group, update) {
  const host = el(group);
  host.addEventListener('click', event => {
    const button = event.target.closest('button');
    if (!button) return;
    selectButton(host, button);
    update(button.dataset);
  });
  update(host.querySelector('[aria-pressed=true]').dataset);
}

const examples = [
  [[1,2,3,4], [5,6,7,8], [9,10,11,12]],
  [[1,2,4,6], [2,3,4,6], [2,4,5,7]],
  [[1,2,3,4], [1,2,3,4], [1,2,3,4]]
];

connect('overlap', ({index}) => {
  const rows = examples[index];
  const unique = Array.from(new Set(rows.flat())).sort((a,b) => a-b);
  const colors = ['#85ead0','#9dc7ff','#ffd08c'];
  const spacing = Math.min(51, 458 / unique.length);
  const targetX = id => 240 + (unique.indexOf(id) - (unique.length-1)/2)*spacing;
  let connectors = '', chips = '';
  rows.forEach((ids, q) => {
    const left = q * 162 + 3;
    chips += '<text x="'+(left+75)+'" y="20" fill="'+colors[q]+'">Q'+q+'</text>';
    ids.forEach((id, i) => {
      const x = left+21+i*36, dest = targetX(id);
      connectors += '<path d="M'+x+' 61 C'+x+' 102 '+dest+' 88 '+dest+' 135" stroke="'+colors[q]+'"/>';
      chips += '<rect x="'+(x-16)+'" y="30" width="32" height="31" rx="5" fill="'+colors[q]+'"/><text x="'+x+'" y="51">'+id+'</text>';
    });
  });
  unique.forEach(id => {
    const x = targetX(id);
    chips += '<rect x="'+(x-17)+'" y="135" width="34" height="32" rx="5" fill="#f2f9f6"/><text x="'+x+'" y="157">'+id+'</text>';
    rows.forEach((row, j) => {
      chips += '<rect x="'+(x-16+11*j)+'" y="174" width="10" height="5" rx="1" fill="'+(row.includes(id)?colors[j]:'#426460')+'"/>';
    });
  });
  el('flow').innerHTML = '<g fill="none" stroke-width="2" opacity=".83">'+connectors+'</g><g text-anchor="middle" fill="#103733">'+chips+'</g>';
  el('flowCount').textContent = '12 次选块 → '+unique.length+' 个不同的块';
  el('flowPct').textContent = '少 '+((1-unique.length/12)*100).toFixed(1)+'%';
  el('flow').setAttribute('aria-label', rows.map((ids,q) => 'Q'+q+' 选中 '+ids.join('、')).join('。')+'。'+el('flowCount').textContent);
});

let part = 0;
function drawLayout(n) {
  const width = 256/n;
  const labels = Array.from({length:n}, (_,i) => String.fromCharCode(65+i));
  const range = i => 'D'+(i*width)+'–'+((i+1)*width-1);
  const stripes = el('stripes');
  if (stripes.childElementCount !== n) {
    stripes.replaceChildren(...labels.map((letter, i) => {
      const button = document.createElement('button');
      button.textContent = letter;
      button.setAttribute('aria-label', letter+' 段，'+range(i));
      button.addEventListener('click', () => { part=i; drawLayout(n); });
      return button;
    }));
  }
  selectButton(stripes, stripes.children[part]);
  el('stride').textContent = '相隔 '+n*32+' B';
  el('layoutResult').textContent = '高亮 '+labels[part]+' 段（'+range(part)+'）。每个 token 分成 '+n+' 段，每段跨 128 个 token 组成一条 4 KiB 的条带。格内数字是 token 序号。';
  for (const mode of ['hnd','nz']) {
    const host = el(mode);
    host.style.setProperty('--cols',mode==='hnd'?n:4);
    host.replaceChildren(...Array.from({length:4*n},(_,i) => {
      const stripe = mode==='hnd'?i%n:Math.floor(i/4);
      const token = mode==='hnd'?Math.floor(i/n):i%4;
      const cell = document.createElement('span');
      cell.textContent = token+labels[stripe];
      if (stripe===part) cell.className='on';
      return cell;
    }));
  }
}
connect('format', ({format}) => {part=0;drawLayout(format==='C8'?8:4);});

function showChunk(i) {
  const fmt=el('series').querySelector('[aria-pressed=true]').dataset.series;
  const m=Number(el('includeMeta').checked);
  const base=profile[fmt].CANN[m][i], opt=profile[fmt].DirectELF[m][i];
  const pct=(1-opt/base)*100;
  const label=fmt+' · 第 '+(i+1)+' 块 · '+(m?'含元数据':'仅主核');
  el('readout').innerHTML='<span>'+label+'</span><b>'+base.toFixed(2)+' → '+opt.toFixed(2)+' ms</b><strong>'+(pct<0?'增加 ':'减少 ')+Math.abs(pct).toFixed(1)+'%</strong>';
  selectButton(el('bars'),el('bars').querySelectorAll('button')[i]);
}
function drawChart({series}) {
  const chosen=el('bars').querySelector('[aria-pressed=true]');
  const idx=chosen?Number(chosen.dataset.idx):15;
  const m=Number(el('includeMeta').checked);
  const max=series==='C8'?120:80;
  const scale=document.createElement('div');
  scale.className='scale';
  scale.setAttribute('aria-hidden','true');
  for(let i=4;i>=0;i--) scale.innerHTML+='<span>'+i*max/4+'</span>';
  el('bars').replaceChildren(scale,...profile[series].CANN[m].map((v,i)=>{
    const other=profile[series].DirectELF[m][i];
    const btn=document.createElement('button');
    btn.dataset.idx=i;
    btn.setAttribute('aria-label','第 '+(i+1)+' 块，CANN '+v.toFixed(2)+' 毫秒，Direct-ELF '+other.toFixed(2)+' 毫秒');
    btn.innerHTML='<i class="base" style="height:'+100*v/max+'%"></i><i class="fast" style="height:'+100*other/max+'%"></i><span>'+(i+1)+'</span>';
    btn.addEventListener('click',()=>showChunk(i));
    btn.addEventListener('focus',()=>showChunk(i));
    return btn;
  }));
  showChunk(idx);
}
connect('series',drawChart);
el('includeMeta').addEventListener('change',()=>drawChart(el('series').querySelector('[aria-pressed=true]').dataset));

for (const mode of ['before','after']) {
  for (let i=0;i<16;i++) {
    const row=Math.floor(i/4), col=i%4;
    const stripe=mode==='before'?col:row;
    const cell=document.createElement('span');
    cell.textContent=(mode==='before'?row:col)+'ABCD'[stripe];
    cell.className='block'+stripe;
    el(mode).append(cell);
  }
}

const navLinks=[...document.querySelectorAll('.chapters a')];
function markChapter() {
  const current=navLinks.filter(link=>document.querySelector(link.hash).getBoundingClientRect().top<130).pop();
  for (const link of navLinks) {
    if(link===current) link.setAttribute('aria-current','location');
    else link.removeAttribute('aria-current');
  }
}
window.addEventListener('scroll',markChapter,{passive:true});
markChapter();
