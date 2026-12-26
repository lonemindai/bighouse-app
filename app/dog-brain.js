
// A fixed 6 Hz step, including after suspension. Only ticking time counts.
'use strict';
const dt = 1 / 6;
const h = new Float32Array(32), drive = new Float32Array(32);
const tau = new Float32Array([
  Infinity, Infinity, 3600, 4,     // 0: chronic fear, neglect, care age, dwell
  .8, .8, 1.2, .55,               // 4: hunger, thirst, fatigue, proximity
  2, 1.6, 3, .3,                  // 8: trust, vitality, distress, startle
  4, .7, 2, 45,                   // 12: comfort, approach, excitement, loneliness
  11, 11, 5, 5,                   // 16: sensory context
  1.8, .6, 3, 20,                 // 20: solicit, hide, watch, misery
  9, 120, 30, 180, 12, 60, 15, 900 // 24: one trace per experience
]);
const sources = [7, 8, 9, 10, 11, 12, 14, 15];
const spots = ['rug', 'food station', 'water bowl', 'bed', 'toy box', 'window', 'door', 'sofa', 'garden'];
const actions = spots.concat('follow');
const moods = ['content', 'hungry', 'thirsty', 'sleepy', 'playful', 'content', 'wary', 'cozy', 'curious'];

// Neither A has columns for h[0:2]. Recurrent B only writes to these
// rows. The dense fast core below also excludes both protected gates.
const rows = [4,5,6,16,17,18,19,20,22,23,24,25,26,27,29,30,31];
const rank = 4, width = h.length - 2, inputs = 17;
const zeros = n => Array(n).fill(0);
const dot = (a,b) => a.reduce((s,v,i) => s + v*b[i], 0);
const mul = (m,x) => m.map(row => dot(row,x));
const add = (a,b) => a.map((v,i) => v + b[i]);
const transpose = m => m[0].map((_,i) => m.map(row => row[i]));

// Four unrestricted decision rows, including threat. There is no
// trainable coordinate for either chronic gate in either direction.
const decisions=[18,19,20,21], levels=zeros(4); // indices relative to h[2:]
const traces=35, coreWidth=width+inputs+traces+1;
const coreRate=.025, stepLimit=.0005, coreLimit=.35;
function emptyCore(){
  return {version:1,rows:decisions.map(()=>zeros(coreWidth)),
    out:spots.map(()=>zeros(decisions.length))};
}
function coreNorm(c) {
  return Math.hypot(...c.rows.flat(),...c.out.flat());
}
function validCore(c) {
  return c?.version===1 && Array.isArray(c.rows) && c.rows.length===4 &&
    c.rows.every(r=>vector(r,coreWidth,coreLimit)) &&
    Array.isArray(c.out) && c.out.length===spots.length &&
    c.out.every(r=>vector(r,4,coreLimit)) && coreNorm(c)<=coreLimit;
}
function coreInput(t,prev) {
  // Live inputs and the replay surrogate see the same observation bank.
  const sensed=t.state ? t.state.slice(32) : Array.from(sensory);
  return prev.concat(t.input,sensed,zeros(traces-sensed.length),1);
}
function coreStep(t,next,activation,dx,output) {
  // dx and output already contain the surface learning rate and event
  // magnitude. Clip the combined update across all rows and readouts.
  const x=coreInput(t,t.prev);
  const change={
    rows:decisions.map(i=>x.map(v=>v*dx[i]*dt/tau[i+2]*(1-activation[i]**2))),
    out:output.map(v=>decisions.map(i=>v*next[i]))
  };
  const size=coreNorm(change);
  if (!size) return;
  const rate=Math.min(coreRate,stepLimit/size);
  const c=papers.core ??= emptyCore();
  for(const k of ['rows','out']) c[k].forEach((row,i)=>{
    for(let j=0;j<row.length;j++) row[j]+=rate*change[k][i][j];
  });
  const norm=coreNorm(c);
  if(norm>coreLimit) {
    for(const m of [c.rows,c.out]) scaleRows(m,(coreLimit-1e-12)/norm);
  }
}

let birthSeed=0x41535452;
function fresh() {
  let seed = birthSeed;
  function random() {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296 - .5;
  }
  h.fill(0);
  // A small seeded A breaks symmetry. B = 0 makes both products exactly zero.
  function factors(n,m) {
    return {A: zeros(rank).map(() => zeros(n).map(() => .16*random())),
            B: zeros(m).map(() => zeros(rank))};
  }
  return {version: 1, updates: 0, rec: factors(width, rows.length),
    out: factors(width + inputs, spots.length), bias: zeros(spots.length)};
}
let papers = fresh(), norm = 0;
const vector = (x,n,max) => Array.isArray(x) && x.length === n &&
  x.every(v => Number.isFinite(v) && Math.abs(v) <= max);
const count = x => Number.isSafeInteger(x) && x >= 0;
// The first seven indices are immutable, including in replay and JEPA.
function extendPapers(p) {
  if (p?.version===1 && vector(p.bias,7,1.5) && Array.isArray(p.out?.B) && p.out.B.length===7)
    return {...p,bias:[...p.bias,0,0],out:{...p.out,B:[...p.out.B,zeros(rank),zeros(rank)]}};
  return p;
}
function valid(p) {
  const matrix = (m,n,w) => Array.isArray(m) && m.length === n &&
    m.every(row => vector(row,w,10));
  return p?.version === 1 && count(p.updates) && vector(p.bias,spots.length,1.5) &&
    matrix(p.rec?.A,rank,width) && matrix(p.rec.B,rows.length,rank) &&
    matrix(p.out?.A,rank,width+inputs) && matrix(p.out.B,spots.length,rank);
}

// Joint Frobenius norm of the two effective deltas, including output bias.
// Share projection between factors, preserving small A's so repeated
// clipping of one product can't erase the other's learning signal.
function scaleRows(m,scale) {
  for (const row of m)
    for (let i = 0; i < row.length; i++) row[i] *= scale;
}
function project() {
  const values = [...papers.bias];
  for (const {A,B} of [papers.rec,papers.out]) {
    // Also bound factors that happen to cancel in the product.
    for (const m of [A,B]) {
      const size = Math.hypot(...m.flat());
      if (size > 3) scaleRows(m,(3-1e-12)/size);
    }
    const columns = transpose(A);
    for (const b of B) values.push(...mul(columns,b));
  }
  norm = Math.hypot(...values);
  if (norm > 1.5) {
    const scale = (1.5 - 1e-12) / norm;
    for (const {A,B} of [papers.rec,papers.out]) {
      const share = Math.hypot(...A.flat()) > .5 ? Math.sqrt(scale) : 1;
      scaleRows(A,share);
      scaleRows(B,scale/share);
    }
    papers.bias = papers.bias.map(v => v*scale);
    norm *= scale;
  }
}

// No base policy. Both effective products and all destination biases
// are exactly zero before the first experience.
function readout(t,next) {
  const x = next.concat(t.input);
  const z = mul(papers.out.A,x);
  const scores = add(mul(papers.out.B,z),papers.bias);
  if (papers.core) {
    const y=decisions.map(i=>next[i]);
    papers.core.out.forEach((row,i)=>scores[i]+=dot(row,y));
  }
  return {x,z,scores};
}
// Explicit one-step surrogate for training on stored tuples. Rehearsal
// must never advance the animal's live levels or its timing detector.
function forward(t,rec=papers.rec) {
  const latent = mul(rec.A,t.prev);
  const d = t.base.slice();
  rec.B.forEach((b,j) => d[rows[j]-2] += dot(b,latent));
  if (papers.core) {
    const x=coreInput(t,t.prev);
    decisions.forEach((i,j)=>d[i]+=dot(papers.core.rows[j],x));
  }
  const activation = d.map(Math.tanh);
  const next = t.prev.map((v,i) => Math.fround(v + dt/tau[i+2]*(activation[i]-v)));
  return {latent,activation,next,...readout(t,next)};
}

// Keep the existing indices and filtered fast core for old lives.

const alpha = .15, beta = 1-alpha;
function filterLevels(prev) {
  // Sample once per real tick. Mixing in the implicit next decision
  // cancels the first-order lag of the filtered feedback on a ramp.
  decisions.forEach((i,j) => levels[j] += beta*(prev[i]-levels[j]));
}
function settle(t,rec) {
  const p = t.prev, x = p.slice(), d = t.base.slice();
  const f = decisions.map(i => p[i]);
  const core=night ? night.core : papers.core;
  const features=core && coreInput(t,p);
  function feedback() {
    decisions.forEach((i,j) => x[i] = beta*levels[j]+alpha*f[j]);
    const latent = mul(rec.A,x);
    rows.forEach((row,j) => d[row-2] = t.base[row-2]+dot(rec.B[j],latent));
    if(core) {
      for(const i of decisions) features[i]=x[i];
      // The adapter has no threat row. Reset it for every solver pass.
      d[19]=t.base[19];
      decisions.forEach((i,j)=>d[i]+=dot(core.rows[j],features));
    }
  }
  // In L2 the implicit gain is at most .15*(1.5+.35)*dt/.6 < .078.
  for (let n=1; n<=16; n++) {
    feedback();
    let residual = 0;
    for (let j=0; j<4; j++) {
      const i = decisions[j];
      const v = p[i]+dt/tau[i+2]*(Math.tanh(d[i])-p[i]);
      residual = Math.max(residual,Math.abs(v-f[j]));
      f[j] = v;
    }
    if (residual <= (1-.078)*1e-10) {
      feedback();
      const next = p.map((v,i) => Math.fround(i>=18 && i<=21 ? f[i-18] :
        v+dt/tau[i+2]*(Math.tanh(d[i])-v)));
      return {next,...readout(t,next)};
    }
  }
  throw Error('Decision core exceeded contraction budget');
}

// A leaky sensory bank beside the 32 inherited units. No new adapter rows
// or columns. Values are normalized to [-1,1] before integration.
const groups = {needs:[4,7], lidar:[32,44], inertial:[44,50],
  contact:[50,57], taste:[57,59], hearing:[59,61], smell:[61,67]};
let sensory = new Float32Array(29);
let frame, frameTick = -100, worldEnabled = false, world, pendingMeal;
let contacts = [0,0,0], noise;
// STDP v1. Source IDs are the existing latent coordinates 7..60.
// No storage for the two chronic units, clocks, hunger, thirst or energy.
// The plasticity rule receives only simultaneous sets of firing IDs.
function timingChannel() {
  const first=7, size=61-first, posts=[11,13,14,22];
  const limit=.25, window=12, decay=Math.exp(-1/3600);
  const kernel=Array.from({length:window+1},(_,i)=>i ? .018*Math.exp(-(i-1)/5) : 0);
  const weights=posts.map(()=>new Float64Array(size));
  const age=new Uint8Array(size), high=new Uint8Array(size);
  const current=new Float64Array(posts.length);
  function clear() {
    age.fill(window+1);
    high.fill(0);
    current.fill(0);
  }
  clear();
  function fire(ids) {
    // Nearest previous crossing. Simultaneous pairs have zero lag and
    // neither sign. Read the old weights before writing today's updates.
    current.fill(0);
    for(let i=0;i<size;i++)if(age[i]<=window)age[i]++;
    for(let k=0;k<posts.length;k++){
      const row=weights[k], post=posts[k]-first;
      const fired=ids.includes(posts[k]);
      let sum=0;
      for(const id of ids){
        const w=row[id-first];
        // A single coincidental pairing cannot inject a reflex.
        if(Math.abs(w)>.12)sum+=Math.sign(w)*(Math.abs(w)-.12);
      }
      current[k]=Math.max(-.12,Math.min(.12,sum));
      for(let i=0;i<size;i++){
        let w=row[i]*decay;
        if(i!==post && fired && age[i]<=window && !ids.includes(i+first)) w+=kernel[age[i]];
        row[i]=Math.min(limit,w);
      }
      if(!fired && age[post]<=window)for(const id of ids){
        const i=id-first;
        row[i]=Math.max(-limit,row[i]-kernel[age[post]]);
      }
    }
    for(const id of ids)age[id-first]=0;
  }
  function crossings(hidden,traces,prime=false) {
    const ids=[];
    for(let i=first;i<61;i++){
      const j=i-first;
      const value=i<32 ? hidden[j] : Math.abs(traces[i-32]);
      const level=i<32 ? .35 : i<44 ? .83 : i<50 ? .35 : i<54 ? .45 : .12;
      if(value<level*.7)high[j]=0;
      if(value>=level && !high[j]){
        high[j]=1;
        ids.push(i);
      }
    }
    if(!prime)fire(ids);
  }
  function apply(d) {
    for(let k=0;k<posts.length;k++)d[posts[k]]+=current[k];
  }
  function valid(data) {
    return data?.version===1 && Array.isArray(data.rows) && data.rows.length===posts.length &&
      data.rows.every((row,k)=>Array.isArray(row) && row.length===size &&
        row[posts[k]-first]===0 && row.every(v=>Number.isFinite(v) && Math.abs(v)<=limit));
  }
  function load(data) {
    clear();
    const ok=valid(data);
    weights.forEach((w,i)=>ok?w.set(data.rows[i]):w.fill(0));
  }
  function resume(s) {
    const list=(a,n,ok)=>Array.isArray(a) && a.length===n && a.every(ok);
    if(!list(s?.age,size,v=>Number.isInteger(v) && v>=0 && v<=window+1) ||
       !list(s.high,size,v=>v===0 || v===1) ||
       !list(s.current,posts.length,v=>Number.isFinite(v) && Math.abs(v)<=.12))return false;
    age.set(s.age);
    high.set(s.high);
    current.set(s.current);
    return true;
  }
  return {clear,crossings,apply,load,valid,resume,
    save:()=>({version:1,rows:weights.map(w=>Array.from(w))}),
    state:()=>({age:Array.from(age),high:Array.from(high),current:Array.from(current)})};
}
const timing=timingChannel();

function sense(packet) {
  // Keep only these ordinary observations. Exact poses never enter replay,
  // papers, or the sensory bank, even during a world-sense experiment.
  const rays=packet.rays;
  if (!Array.isArray(rays) || ![0,24].includes(rays.length) ||
      !rays.every(r=>Number.isFinite(r?.bearing) && Number.isFinite(r.range) &&
        r.range>=0 && r.range<=8) ||
      !vector(packet.motion,6,1e6) || !vector(packet.paws,4,1) ||
      !Array.isArray(packet.taste) || packet.taste.length!==2 ||
      !packet.taste.every(q=>q===null || (Number.isFinite(q) && q>=0 && q<=1))) return;
  // A whisker gives a relative position, never a global pose. Retain the
  // nearest toy return independently of the named toy-box destination.
  const toy=rays.filter(r=>r.kind==='toy').sort((a,b)=>a.range-b.range)[0];
  frame = {rays, motion:packet.motion, paws:packet.paws,
    ball:toy && {bearing:toy.bearing,range:toy.range+.205,seq:packet.seq},
    toyTouch:vector(packet.toyTouch,4,1)?packet.toyTouch:undefined,
    taste:packet.taste, seq:packet.seq, travelling:packet.travelling===true};
  if(Array.isArray(packet.smell) && packet.smell.length===2 &&
      packet.smell.every(s=>Number.isFinite(s?.bearing) && Math.abs(s.bearing)<=Math.PI &&
        Number.isFinite(s.intensity) && s.intensity>=0 && s.intensity<=1)) {
    enableNose();
    frame.smell=packet.smell.map(({bearing,intensity})=>({bearing,intensity}));
  }
  frameTick = ticks;
  if (worldEnabled) world = packet.world;
  for (const sound of packet.sounds || []) {
    if (!noise || sound.level > noise.level) noise = sound;
    // A louder noise in the same batch must not swallow a word.
    if (sound.kind==='voice' && typeof sound.cue==='string' && sound.cue.length<=64) cueHeard=sound.cue;
  }
}
function touch(site,pressure) {
  const i = ['head','back','ear'].indexOf(site);
  if (i >= 0 && Number.isFinite(pressure))
    contacts[i] = Math.max(contacts[i],bound(pressure));
}
function perceive() {
  const input = zeros(sensory.length);
  if (ticks-frameTick > 3) { frame = undefined; world = undefined; }
  const rays = frame?.rays || [];
  for (let i=0;i<12;i++) {
    const d = Math.min(rays[i]?.range ?? 8,rays[i+12]?.range ?? 8);
    input[i] = 1-d/8;
  }
  const motion = frame?.motion;
  if (motion) for (let i=0;i<6;i++) input[12+i] = bound(motion[i]/(i<3?12:6));
  // Preserve paw identity. Floor support is positive and toy pressure
  // negative, so contact remains distinguishable on a fully loaded foot.
  for (let i=0;i<4;i++) input[18+i] = frame?.toyTouch?.[i] ?
    -frame.toyTouch[i] : frame?.paws?.[i] || 0;
  for (let i=0;i<3;i++) input[22+i] = contacts[i];
  for (let i=0;i<2;i++) {
    const q = frame?.taste?.[i];
    if (Number.isFinite(q)) input[25+i] = 2*q-1;
  }
  // Each intensity and its two directional components decay like taste.
  frame?.smell?.forEach(({bearing,intensity},i)=>{
    const j=29+3*i;
    input[j]=intensity;
    input[j+1]=intensity*Math.sin(bearing);
    input[j+2]=intensity*Math.cos(bearing);
  });
  let bearing;
  if (noise) {
    input[27] = noise.level*Math.sin(noise.bearing);
    input[28] = noise.level*Math.cos(noise.bearing);
    if (noise.level>.04) bearing = noise.bearing;
  }
  if (worldEnabled && world) {
    const [x,,z,yaw] = world.dog, [ax,,az] = world.avatar;
    const delta = Math.atan2(ax-x,az-z)-yaw;
    bearing = Math.atan2(Math.sin(delta),Math.cos(delta));
  }
  if (bearing !== undefined && !room.pet.sleeping)
    postMessage({type:'orient',bearing});
  noise = undefined;
  contacts.fill(0);
  for (let i=0;i<sensory.length;i++)
    sensory[i] += (i<12?.45:.65)*(bound(input[i])-sensory[i]);
}
function latentState() {
  return Array.from(h).concat(Array.from(sensory));
}

// A need episode spans goals, sleep and reload. Only actual relief
// replenishes its budget. Retracing a path cannot earn the same rise twice.
const approachCap=.2;
function newEpisode() { return {peak:0,spent:0,interest:0,active:false}; }
let approach=[newEpisode(),newEpisode()];
function validEpisode(e){
  return typeof e?.active==='boolean' && Number.isFinite(e.peak) && e.peak>=0 && e.peak<=1 &&
    Number.isFinite(e.spent) && e.spent>=0 && e.spent<=approachCap &&
    Number.isFinite(e.interest) && e.interest>=0 && e.interest<=approachCap;
}
const resources=['food station','water bowl'];
function executing() {
  return pendingMeal ? resources[pendingMeal.kind==='water'?1:0] : target;
}
function reinforceApproach() {
  const last=history.at(-1);
  for(let i=0;i<2;i++){
    const e=approach[i], smell=frame?.smell?.[i];
    const need=bound(((i ? room.pet.waterNeed : room.pet.foodNeed)-50)/50);
    if(!smell?.intensity || need<=0 || room.pet.sleeping || !(i?room.water_ready:room.bowl)) {
      e.active=false;
      e.interest=0;
      continue;
    }
    const rise=e.active ? Math.max(0,smell.intensity-e.peak) : 0;
    e.active=true;
    e.peak=Math.max(e.peak,smell.intensity);
    if(!last || actions[last.choice]!==executing()) continue;
    const amount=Math.min(approachCap-e.spent,.4*need*rise);
    if(amount<=0) continue;
    // Credit just this action. Old trips to the same place did not earn it.
    e.spent+=amount;
    e.interest=Math.min(approachCap,e.interest+amount);
    reward(last,amount);
  }
}
// Investigate the direction of a newly reinforcing scent. This transient
// orienting response spends interest once and never sets an engine spot.
function sniff() {
  if(pendingMeal || !frame?.smell) return;
  const i=Number(approach[1].interest>approach[0].interest);
  if(approach[i].interest<.001 || target===resources[i]) return;
  approach[i].interest=0;
  return resources[i];
}

// A station choice can cause immediate consumption at the server. First
// walk to the measured surface, sample there, then commit the named spot.
// The time limit also releases a dog blocked by a moving avatar.
function sampleMeal(goal,probe) {
  const food = goal==='food station', water = goal==='water bowl';
  if (pendingMeal?.probe && (!frame?.smell || !(food?room.bowl:room.water_ready) ||
      (food?room.pet.foodNeed:room.pet.waterNeed)<=50)) {
    pendingMeal=undefined;
    postMessage({type:'cancelSample'});
    return true;
  }
  if (!frame || (!food && !water) || goal===target ||
      !(food?room.bowl:room.water_ready)) {
    pendingMeal = undefined;
    return false;
  }
  const kind = food?'food':'water';
  if (pendingMeal?.kind!==kind) pendingMeal = {kind,start:ticks,wait:0,probe:!!probe};
  const q = frame.taste?.[food?0:1];
  if (Number.isFinite(q) && (q>=.4 || ++pendingMeal.wait>18)) {
    pendingMeal = undefined;
    return false;
  }
  // A blocked attempt must not earn a meal from across the house.
  if (ticks-pendingMeal.start>=180) {
    pendingMeal=undefined;
    h[3]=0;
    postMessage({type:'cancelSample'});
    return true;
  }
  if(pendingMeal.probe) {
    const cue=frame.smell?.[food?0:1];
    if(!cue?.intensity || (food?room.pet.foodNeed:room.pet.waterNeed)<=50) {
      pendingMeal=undefined;
      postMessage({type:'cancelSample'});
    } else {
      postMessage({type:'sample',kind,seq:frame.seq,bearing:cue.bearing,intensity:cue.intensity,probe:true});
    }
    return true;
  }
  let hit;
  for (const ray of frame.rays || []) {
    if (ray.kind===kind && (!hit || ray.range<hit.range)) hit=ray;
  }
  postMessage({type:'sample',kind,seq:frame.seq,
    bearing:hit?.bearing,range:hit?.range});
  return true;
}

// Two sparse residual heads. Each row sees its own state, selected coupled
// units, a constant and a one-hot destination. Zero weights give persistence.
// Chronic inputs pass through unchanged and have no trainable output rows.
const horizons = [60,600];
const links = {
  8:[0,1,11,12], 9:[10], 10:[4,5,11], 14:[13], 15:[2,7,12],
  16:[17,26,7], 17:[16], 18:[19,7,30], 19:[18],
  20:[18,19,7,8,9,13,14,24,25,29,31], 21:[0,1,11,28],
  22:[16,17,7,26,27], 23:[10,27,15,1]
};
let parameters = 0;
const layout = zeros(width).map((_,j) => {
  const i = j+2, start = parameters;
  const from = [i,...(i >= 24 ? [sources[i-24]] : links[i] || [])];
  parameters += from.length + 1 + spots.length;
  return {i,start,from};
});
const originalParameters = parameters;
for (let i=32;i<61;i++) {
  layout.push({i,start:parameters,from:[i]});
  parameters+=2+spots.length;
}
// Append smell rows only once a nose exists. Old/headless trajectories
// retain their byte format. Preserve the entire trained prefix in place.
const legacyParameters=parameters;
function enableNose() {
  if(sensory.length===traces) return;
  const old=sensory;
  sensory=new Float32Array(traces);
  sensory.set(old);
  for(let i=61;i<67;i++){
    layout.push({i,start:parameters,from:[i]});
    parameters+=2+spots.length;
  }
  weights.forEach((w,i)=>{
    weights[i]=new Float32Array(parameters);
    weights[i].set(w);
  });
}
// Legacy 32- and 61-unit predictor rows place couplings immediately
// after seven action coefficients. Insert two zero coefficients per row.
function expandHead(w) {
  if (!Array.isArray(w)) return w;
  if (w.length!==originalParameters-2*width && w.length!==legacyParameters-2*(61-2) && w.length!==parameters-2*layout.length) return w;
  const result=[];
  let j=0;
  for (const {from} of layout) {
    if (j===w.length) break;
    result.push(...w.slice(j,j+8),0,0,...w.slice(j+8,j+8+from.length));
    j+=8+from.length;
  }
  return result;
}
const weights = horizons.map(() => new Float32Array(parameters));
const bound = (v,limit=1) => v < -limit ? -limit : v > limit ? limit : v;
function predict(state,choice,head) {
  const w = weights[head], future = Array.from(state);
  for (const {i,start,from} of layout) {
    if (i>=state.length) break;
    let y = state[i] + w[start] + (choice<spots.length ? w[start+1+choice] : 0);
    let p = start+1+spots.length;
    for (const j of from) y += state[j]*w[p++];
    future[i] = bound(y);
  }
  return future;
}

// Normalized online delta rule. The observed target is always detached.
function fit(state,choice,head,goal,rate=.24) {
  const w = weights[head], future = predict(state,choice,head);
  for (const {i,start,from} of layout) {
    if (i>=state.length || (goal && i>=goal.length)) break;
    let size = choice<spots.length ? 2 : 1;
    for (const j of from) size += state[j]**2;
    const observed = goal ? goal[i] : (i<32?h[i]:sensory[i-32]);
    const change = rate*(observed-future[i])/size;
    // Keep online weights inside the same bounds accepted on restore.
    const spot = start+1+choice;
    w[start] = bound(w[start]+change,10);
    if (choice<spots.length) w[spot] = bound(w[spot]+change,10);
    let p = start+1+spots.length;
    for (const j of from) {
      w[p] = bound(w[p]+state[j]*change,10);
      p++;
    }
  }
}

// Prequential calibration. Once per second, issue a forecast AND its bound
// together. Compare to the actual future before any update on that target.
// Consecutive samples overlap, so this is empirical coverage, not iid proof.
function newAudit() {
  return {pending:[],errors:[],limit:null,last:null};
}
let audit = horizons.map(newAudit);
function auditForecasts() {
  if (ticks%6) return;
  const truth = latentState();
  for (const a of audit) {
    const issued = a.pending[0];
    if (!issued || issued.due!==ticks) continue;
    a.pending.shift();
    let sum=0;
    for (let i=0;i<issued.future.length;i++) sum+=(truth[i]-issued.future[i])**2;
    const error=Math.sqrt(sum/issued.future.length);
    a.last={tick:ticks,error,limit:issued.limit,
      inside:issued.limit===null?null:error<=issued.limit};
    a.errors.push(error);
    if (a.errors.length>256) a.errors.shift();
    if (a.errors.length>=40) {
      const sorted=a.errors.slice().sort((x,y)=>x-y);
      a.limit=sorted[Math.ceil(.95*(sorted.length+1))-1];
    }
  }
}
function issue(state,choice) {
  if (ticks%6 || choice<0) return;
  audit.forEach((a,k)=>a.pending.push({due:ticks+horizons[k],
    future:predict(state,choice,k),limit:a.limit}));
}
function certificate() {
  return audit.map((a,k)=>({seconds:horizons[k]/6,quantile:.95,
    samples:a.errors.length,limit:a.limit,last:a.last}));
}
// A cold or breached horizon contributes no relief. Never change direct
// scores, hormone learning, surprise, or reflexes on account of trust.
function trusted(k) {
  return audit[k].last?.inside===true && ticks-audit[k].last.tick<=horizons[k];
}
function validAudit(data) {
  const limit=v=>v===null || (Number.isFinite(v) && v>=0 && v<=2);
  return Array.isArray(data) && data.length===2 && data.every((a,k)=>
    a && Array.isArray(a.errors) && a.errors.length<=256 &&
    a.errors.every(v=>v!==null && limit(v)) && limit(a.limit) &&
    (a.last===null || (count(a.last?.tick) && limit(a.last.limit) &&
      Number.isFinite(a.last.error) && limit(a.last.error) &&
      a.last.inside===(a.last.limit===null?null:a.last.error<=a.last.limit))) &&
    Array.isArray(a.pending) && a.pending.length<=horizons[k]/6 &&
    a.pending.every((p,i)=>count(p?.due) && p.due%6===0 && p.due>ticks &&
      p.due<=ticks+horizons[k] && (!i || p.due>a.pending[i-1].due) &&
      (vector(p.future,61,1) || vector(p.future,67,1)) && limit(p.limit)));
}

// A high station logit signals an unmet need. Value its reduction, holding
// the current sensory context fixed for every hypothetical readout.
const pressure = s => Math.log1p(Math.exp(s[4])+Math.exp(s[5])+Math.exp(s[6]));
let lookahead = .15;
function anticipate(t,scores) {
  const now = pressure(h);
  for (let c = 0; c < spots.length; c++) {
    let relief = 0;
    for (let k = 0; k < horizons.length; k++) {
      if (!trusted(k)) continue;
      const next = predict(h,c,k);
      relief += now-pressure(next);
    }
    scores[c] += lookahead*relief/horizons.length;
  }
}

// For y = BAx, apply the outer products g (Ax)^T and (B^T g) x^T.
function gradient({A,B},x,z,g) {
  const dz = mul(transpose(B),g);
  const dx = mul(transpose(A),dz);
  function update(m,u,v) {
    m.forEach((row,i) => {
      for (let j = 0; j < row.length; j++) row[j] += u[i]*v[j];
    });
  }
  update(B,g,z);
  update(A,dz,x);
  return dx;
}
function step(t,rate) {
  const {latent,activation,next,x,z,scores} = forward(t);
  if (t.companion) scores.push(t.cue ? cueScore(t.cue) : 0);
  const peak = Math.max(...scores);
  const exp = scores.map(v => Math.exp(v-peak));
  const sum = exp.reduce((a,b) => a+b);
  const g = exp.slice(0,spots.length).map((v,i) => rate*t.reward*((i === t.choice) - v/sum));
  if (t.cue) cueStep(t.cue,rate*t.reward*((t.choice===spots.length) - exp[spots.length]/sum));
  // Coming teaches the word and nothing else, or every word would come to mean come.
  if (t.choice===spots.length) return;
  papers.bias = add(papers.bias,g);
  const dx = gradient(papers.out,x,z,g);
  if(papers.core) {
    const back=mul(transpose(papers.core.out),g);
    decisions.forEach((i,j)=>dx[i]+=back[j]);
  }
  coreStep(t,next,activation,dx,g);
  recurrentStep(t,latent,activation,dx);
}
function recurrentStep(t,latent,activation,dx) {
  const dd = rows.map(i => dx[i-2]*dt/tau[i]*(1-activation[i-2]**2));
  gradient(papers.rec,t.prev,latent,dd);
}

// Experimental auxiliary loss: replay just the origin step and differentiate
// half-MSE through a fixed predictor into the masked recurrent factors.
let auxiliaryWeight = 0;
function auxiliaryStep({t,head,goal},rate) {
  const {next,latent,activation} = forward(t);
  const state = t.state.slice(0,2).concat(next);
  const future = predict(state,t.choice,head), dx = zeros(width);
  for (const {i,start,from} of layout) {
    if (i>=32) break;
    if (Math.abs(future[i]) >= 1) continue;
    const g = rate*(goal[i]-future[i])/width;
    dx[i-2] += g;
    let p = start+1+spots.length;
    for (const j of from) {
      if (j >= 2) dx[j-2] += g*weights[head][p];
      p++;
    }
  }
  coreStep(t,next,activation,dx,zeros(spots.length));
  recurrentStep(t,latent,activation,dx);
}

// Waking choices are the only source of episodes. Each pair of printable
// characters stores a signed 12-bit sample. Keep ordinary traces,
// never world poses or a generated target. Quantization affects replay only.
const alphabet='ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_';
function pack(values,scale=2047) {
  let result='';
  for (const x of values) {
    const n=2048+Math.round(bound(x*scale,2047));
    result+=alphabet[n>>6]+alphabet[n&63];
  }
  return result;
}
function unpack(s,scale=2047) {
  const values=[];
  for (let i=0;i<s.length;i+=2)
    values.push((64*alphabet.indexOf(s[i])+alphabet.indexOf(s[i+1])-2048)/scale);
  return values;
}
const dayCap=256, nightCap=256;
let day=[], night=null;
function remember(t,peak) {
  if (day.length===dayCap) {
    // Protect the recent half. Evict the least salient older experience,
    // oldest first for ties, keeping earlier surprises and rewards.
    let victim=0;
    const priority=e=>e.peak+Math.abs(e.reward);
    for(let i=1;i<dayCap/2;i++) if(priority(day[i])<priority(day[victim])) victim=i;
    day.splice(victim,1);
  }
  day.push({tick:t.tick,choice:t.choice,inviting:t.inviting,companion:t.companion, ...(t.cue && {cue:t.cue}),
    prev:pack(t.prev),base:pack(t.base,64),input:pack(t.input,512),
    state:pack(t.state),goals:[null,null],peak,reward:0,
    fear:!!(pulse.flicked || pulse.yelled || h[11]>.2 || h[21]>.22)});
}
function diary() {
  return {version:1,day,night};
}
function restoreDiary(log) {
  const packed=(s,n)=>typeof s==='string' && s.length===2*n && !/[^A-Za-z0-9_-]/.test(s);
  if (log?.version!==1 || !Array.isArray(log.day) || log.day.length>dayCap) return;
  const n=log.night;
  if (n!==null && !(count(n?.cursor) && n.cursor<=Math.min(nightCap,log.day.length) &&
      count(n.stats?.updates) && Number.isFinite(n.stats.norm) && n.stats.norm>=0 &&
      n.stats.norm<=1.5 && valid({...papers,rec:n.rec}))) return;
  // The frozen bedtime adapter bypasses project(). Check its effective
  // norm independently before letting it enter the implicit solve.
  if (n) {
    if(n.core!==undefined && !validCore(n.core)) return;
    const columns=transpose(n.rec.A);
    if (Math.hypot(...n.rec.B.flatMap(b=>mul(columns,b)))>1.5+1e-12) return;
  }
  const seen=new Set();
  for (const e of log.day) {
    if (!count(e?.tick) || e.tick>ticks || seen.has(e.tick) ||
        !count(e.choice) || e.choice>=actions.length || typeof e.inviting!=='boolean' ||
        typeof e.fear!=='boolean' || !validTrace(e.cue) || !Number.isFinite(e.reward) || Math.abs(e.reward)>2 ||
        !Number.isFinite(e.peak) || e.peak<0 || e.peak>2/.03 ||
        !packed(e.prev,width) || !packed(e.base,width) || !packed(e.input,inputs) ||
        !(packed(e.state,61) || packed(e.state,67)) || !Array.isArray(e.goals) || e.goals.length!==2 ||
        !e.goals.every((s,k)=>s===null || ((packed(s,61) || packed(s,67)) && e.tick+horizons[k]<=ticks))) return;
    seen.add(e.tick);
  }
  day=log.day;
  night=n;
}
function sleepTransition(asleep) {
  if (!!night===asleep) return;
  // Break timing across sleep. Replay has no path to the spike detector.
  timing.clear();
  timing.crossings(h.subarray(7),sensory,true);
  if (asleep) {
    train(); // settle outstanding real credit equally in both arms
    day.sort((a,b)=>b.peak-a.peak || a.tick-b.tick);
    // Real sleep dynamics keep using the bedtime recurrence. Only trained
    // weights survive the night. The server owns both sleep and wake.
    night={cursor:0,...(papers.core && {core:JSON.parse(JSON.stringify(papers.core))}),stats:{norm,updates:papers.updates},
      rec:{A:papers.rec.A.map(r=>r.slice()),B:papers.rec.B.map(r=>r.slice())}};
  } else {
    night=null;
    day=[]; // discard even unfinished work on the first waking observation
  }
  history=[];
  auxiliary=[];
  pendingMeal=undefined;
  forecasts=[];
  for (const a of audit) a.pending=[];
  surprise=0;
  lastSpot=lastMood=undefined;
}
function replayOne() {
  if (night.cursor>=Math.min(nightCap,day.length)) return;
  const e=day[night.cursor++];
  // No integrate/choose/observe, event credit, forecasts or callbacks.
  // One exposure only. Fear and aversive outcomes get quarter strength.
  const weight=e.fear || e.reward<0 ? .25 : 1;
  if (e.reward) {
    step({...e,state:unpack(e.state),prev:unpack(e.prev),base:unpack(e.base,64),input:unpack(e.input,512)},.02*weight);
    project();
    papers.updates++;
  }
  const origin=unpack(e.state);
  e.goals.forEach((goal,k)=>{
    if (goal!==null) fit(origin,e.choice,k,unpack(goal),.04*weight);
  });
}

let ticks = 0, history = [];
const horizon = 720;
let auxiliary = [], forecasts = [], surprise = 0;
let typical = Array(h.length).fill(.25);
function learnFuture() {
  auditForecasts();
  let peak=0;
  // Score an actual forecast issued ten seconds ago, before learning.
  // Compare each residual to its own 20 s running scale. A small floor
  // keeps quiet units finite. Hold the peak until the next heartbeat.
  // Dwell (3) resets mechanically on moves, even in a perfectly quiet room.
  const due = forecasts[ticks % horizons[0]];
  if (due) {
    for (let i = 0; i < h.length; i++) {
      if (i === 3) continue;
      const error = Math.abs(h[i]-due[i]);
      peak = Math.max(peak,error/(.03+typical[i]));
      typical[i] += (error-typical[i])/120;
    }
  }
  surprise=Math.max(surprise,peak);
  for (const t of history) {
    const head = horizons.indexOf(ticks-t.tick);
    if (head < 0 || !t.state) continue;
    const e=day.find(e=>e.tick===t.tick);
    if (e) e.goals[head]=pack(latentState());
    fit(t.state,t.choice,head);
    if (auxiliaryWeight) auxiliary.push({t,head,goal:Array.from(h)});
  }
  return peak;
}
function reward(t,value) {
  t.reward+=value;
  const e=day.find(e=>e.tick===t.tick);
  if(e) {
    e.reward=bound(e.reward+value,2);
    if(value<0) e.fear=true;
  }
}
function credit(spot,value) {
  if (room?.out) return;
  // Attribute an event before an engine action can move the dog. Share
  // credit among recent decisions at that spot, favouring the latest.
  const matches = history.filter(t => actions[t.choice] === spot && ticks-t.tick < horizon);
  const weight = t => 1 - (ticks-t.tick)/horizon;
  const total = matches.reduce((s,t) => s + weight(t),0);
  for (const t of matches) {
    reward(t,value*weight(t)/total);
  }
}
function train() {
  const batch = history.filter(t => t.reward);
  if (batch.length || auxiliary.length) {
    for (const t of batch) t.reward = Math.max(-2,Math.min(2,t.reward));
    const mass = batch.reduce((s,t) => s + Math.abs(t.reward),0);
    const rate = .02 / Math.max(1,mass/4);
    for (let epoch = 0; epoch < 3; epoch++) {
      for (const t of batch) step(t,rate);
      for (const example of auxiliary)
        auxiliaryStep(example,.02*auxiliaryWeight/Math.max(1,auxiliary.length/4));
      project();
    }
    if (batch.length) papers.updates++;
    auxiliary = [];
    // Consume each event once. A choice can still earn later rewards.
    for (const t of batch) t.reward = 0;
  }
  history = history.filter(t => ticks-t.tick < horizon);
  return batch.length > 0;
}

// A cue is a sound with an identity: a fixed sparse code of its letters. No
// word is known in advance. What it means is the weight life puts on it.
const cueUnits=32, cueTau=10, cueSpan=90; // 10 s trace, 15 s window
const cueStepLimit=.005;
const cueTrace=new Float32Array(cueUnits);
let cueUntil=0, cueHeard, cueDraw=false;
function cueCode(text) {
  let hash=2166136261;
  for (const c of text) hash=Math.imul(hash^c.codePointAt(0),16777619)>>>0;
  const units=[];
  while (units.length<3) {
    hash=(Math.imul(hash,1664525)+1013904223)>>>0;
    const unit=hash>>>27;
    if (!units.includes(unit)) units.push(unit);
  }
  return units;
}
const validCue=c=>c?.version===1 && vector(c.w,cueUnits,coreLimit) && Math.hypot(...c.w)<=coreLimit;
const validTrace=c=>c===undefined || (Array.isArray(c) && c.length<=cueUnits &&
  c.every(e=>Array.isArray(e) && count(e[0]) && e[0]<cueUnits && Number.isFinite(e[1]) && Math.abs(e[1])<=1));
const cueNow=()=>Array.from(cueTrace,(v,i)=>[i,v]).filter(e=>e[1]>.001);
const cueScore=cue=>papers.cue ? cue.reduce((s,[i,v])=>s+papers.cue.w[i]*v,0) : 0;
function cueStep(cue,g) {
  const size=Math.abs(g)*Math.hypot(...cue.map(e=>e[1]));
  if (!size) return;
  const rate=Math.min(1,cueStepLimit/size);
  const c=papers.cue ??= {version:1,w:zeros(cueUnits)};
  for (const [i,v] of cue) c.w[i]+=rate*g*v;
  const norm=Math.hypot(...c.w);
  if (norm>coreLimit) scaleRows([c.w],(coreLimit-1e-12)/norm);
}
function cueClose() {
  cueUntil=0;
  cueDraw=false;
  cueTrace.fill(0);
}
function cueTick() {
  const word=cueHeard, p=room.pet;
  cueHeard=undefined;
  if (cueUntil && ticks>=cueUntil) cueClose();
  // Sleep, tiredness, fear, want, a meal under way and a rough hand all win.
  if (!p.alive || p.sleeping || room.out || p.energy<=25 || Math.max(h[0],h[11],h[21])>=.2 ||
      p.hunger<=45 || p.thirst<=45 || pendingMeal || pulse.yelled || pulse.flicked) {
    cueClose();
    return;
  }
  for (let i=0;i<cueUnits;i++) cueTrace[i]*=Math.exp(-dt/cueTau);
  if (word!==undefined && !cueUntil) {
    for (const unit of cueCode(word)) cueTrace[unit]=1;
    cueUntil=ticks+cueSpan;
    cueDraw=true;
  }
}

const pulse = {petted: 0, played: 0, yelled: 0, flicked: 0, fed: 0};
let room, distance, previousDistance, target;

function observe(state, range, contact) {
  // The house gauges read 100 when full. Every drive below works on the lack.
  state={...state,pet:{...state.pet,foodNeed:100-state.pet.hunger,waterNeed:100-state.pet.thirst}};
  // A snapshot on connection is a baseline. Accumulate distinct actions
  // between steps, including repeats with the same narration.
  const a = state.last_action || '';
  if (room && (a !== room.last_action || state.last_action_at !== room.last_action_at)) {
    if (contact) touch(contact.site,contact.pressure);
    else if (contact===undefined) {
      // Legacy state senders can still describe a touch in words.
      if (a.startsWith('you stroke')) touch('head',.25);
      if (a.startsWith('you pet')) touch('back',.35);
      if (a.startsWith('you flick')) touch('ear',1);
    }
    if (/^you (pet the dog|stroke the dog)/.test(a)) { pulse.petted++; credit(target,1); }
    if (a.startsWith('you get the ball') && a.includes('it comes')) { pulse.played++; credit(target,1); }
    if (a.startsWith('you yell')) { pulse.yelled++; credit(target,-1); }
    if (a.startsWith('you flick')) { pulse.flicked++; credit(target,-1); }
    if (a.startsWith('you put a meal')) pulse.fed++;
  }
  // Relief reinforces the experienced location. A full bowl alone earns nothing. The engine may serve food or water
  // between actions, even when last_action stays the same.
  if (room) {
    const p = state.pet, before = room.pet;
    // Refills can raise source strength while the dog stands still.
    if(state.bowl>room.bowl || pulse.fed) approach[0].active=false;
    if(state.water_ready && !room.water_ready) approach[1].active=false;
    if(p.foodNeed<before.foodNeed && p.at===resources[0]) approach[0]=newEpisode();
    if(p.waterNeed<before.waterNeed && p.at===resources[1]) approach[1]=newEpisode();
    if (p.foodNeed < before.foodNeed) credit(p.at,1);
    if (p.waterNeed < before.waterNeed) credit(p.at,1);
    if (p.energy > before.energy) credit(p.at,1);
    // Fed or watered where it came to: coming earned that too.
    if (target==='follow' && range<1.3 && (p.foodNeed<before.foodNeed || p.waterNeed<before.waterNeed))
      credit('follow',1);
  }
  if (!room || room.pet.at !== state.pet.at) {
    // Acknowledge our own move, or start a new dwell for an engine action.
    if (target && target !== state.pet.at) {
      h[3] = 0;
      lastSpot = undefined;
    }
    // A change of dog spot isn't an approaching avatar.
    if (target !== state.pet.at || room) previousDistance = range;
    target = state.pet.at;
  }
  // Back from the park. Say where it wants to be again.
  if (room?.out && !state.out) lastSpot=lastMood=undefined;
  sleepTransition(!!state.pet.sleeping);
  room = state;
  distance = range;
}

function integrate() {
  perceive();
  if(!room.out) reinforceApproach();
  const p = room.pet;
  const hunger = p.foodNeed / 100, thirst = p.waterNeed / 100, energy = p.energy / 100;
  const happy = p.happiness / 100, health = p.health / 100, trust = p.affection / 100;
  const bowl = room.bowl, water = +room.water_ready, asleep = +p.sleeping;
  const approaching = +(distance < previousDistance);
  previousDistance = distance;
  const {petted, played, yelled, flicked, fed} = pulse;

  // Invert the exponential clock trace to recover seconds since care.
  if (petted || played || fed) h[2] = 0;
  const seconds = Math.log1p(-h[2]) / Math.log1p(-dt / tau[2]) * dt;
  const neglected = Math.max(0, asleep ? 0 : Math.min(1, seconds / 3600 - 3),
    (Math.max(hunger, thirst) - .8) * 5);

  // The chronic gates open only to write. No spontaneous leak or healing.
  // A volley between samples has the same effect as separate pulses.
  drive[0] = drive[1] = 10;
  tau[0] = dt / (1 - Math.exp(-.18*flicked - .12*yelled));
  tau[1] = neglected > 0 ? 7200 / neglected : Infinity;
  drive[2] = drive[3] = 10;

  // Homeostatic and sensory traces update on their own time scales.
  drive[4] = 4*(hunger-.5) + .05*bowl + .2*fed;
  drive[5] = 4*(thirst-.5) + .05*water;
  drive[6] = 5*(.3-energy) + 6*asleep;
  drive[7] = 2 - distance;
  drive[8] = 4*(trust-.43) - 2*h[0] - 1.8*h[1] + .4*h[12] - h[11];
  drive[9] = happy + energy + health - 1.8 - .4*h[10];
  drive[10] = 1.3 - health - happy + .35*(h[4]+h[5]) + h[11];
  const inertia = Math.hypot(...sensory.subarray(12,18));
  const support = sensory.subarray(18,22).reduce((a,b)=>a+Math.max(0,b),0)/4;
  const batting = Math.max(0,...sensory.subarray(18,22).map(v=>-v));
  const soft = sensory[22]+sensory[23], sharp = sensory[24];
  const sound = Math.hypot(sensory[27],sensory[28]);
  // Ordinary steering turns at 2π rad/s. Yaw informs watchfulness,
  // but the dog's own deliberate turn should not trigger a flight reflex.
  const jolt=Math.hypot(...sensory.subarray(12,16),sensory[17]);
  drive[11] = 6*sharp + 3*yelled + .79*h[11] + .55*Math.max(0,jolt-.55);
  drive[12] = 13*soft + 2*played + fed + .76*h[12] +
    .16*support + .35*(sensory[25]+sensory[26]);
  drive[13] = 2*approaching + .35*h[13] + 1.8*sound;
  drive[14] = .6*batting + 3*played + .6*petted + .65*h[14] + .3*h[13];
  drive[15] = Math.min(2, seconds/600) - .5*h[7] - h[12];

  // Sensor and hormone traces provide context only. No play rhythm,
  // built-in solicitation or association between danger and a location.
  drive[16]=sensory[0]-sensory[6];
  drive[17]=inertia;
  drive[18]=batting;
  drive[19]=soft;
  drive[20]=h[7];
  drive[21]=Math.max(h[0],h[11],h[1]);
  drive[22]=sound;
  drive[23]=h[10];
  sources.forEach((source,i) => drive[24+i] = h[source]);
  if(!asleep)timing.apply(drive);
  const t = {
    tick: ticks, reward: 0, companion:!!room.companion, inviting: target === 'toy box',
    prev: Array.from(h.subarray(2)), base: Array.from(drive.subarray(2)),
    input: [hunger,thirst,energy,happy,health,trust,bowl/2,water,asleep,
      Math.min(1,distance/8),approaching,Math.min(1,seconds/3600),+!!petted,+!!played,+!!yelled,+!!flicked,+!!fed]
  };
  filterLevels(t.prev);
  const {next,scores} = settle(t,night?.rec ?? papers.rec);
  h.set(next,2);
  for (let i = 0; i < 2; i++) h[i] += dt/tau[i]*(Math.tanh(drive[i])-h[i]);
  if (asleep) {
    cueHeard=undefined;
    cueClose();
    replayOne();
    return;
  }
  cueTick();
  timing.crossings(h.subarray(7),sensory);
  // Read-only motor command.
  const fear=Math.max(0,h[0],h[11],h[21]);
  t.peak=learnFuture();
  if(!room.out) choose(t,scores);
  else forecasts[ticks % horizons[0]] = null;
  const interested=target==='toy box' && scores[4]>0 && !pendingMeal && fear<.2;
  // Before social reinforcement a follow trial only samples a single
  // location. Repeated tracking requires the reference action to win.
  const track=!room.out && !t.cue && t.companion && target==='follow' && scores.every((v,i)=>i===3 || v<0);
  postMessage({type:'motor',track,
    crouch:fear,toy:interested ? frame?.ball : undefined});
}

const dwellThreshold = 1 - (1 - dt / tau[3]) ** 23.5; // 24 steps
let lastSpot, lastMood, drawState;
// Persist the exploration stream so reloading a life cannot reroll its
// very next decision. This number carries no destination preference.
function drawUnit() {
  if (drawState===undefined) drawState=Math.floor(Math.random()*4294967296);
  drawState=(Math.imul(drawState,1664525)+1013904223)>>>0;
  return drawState/4294967296;
}
function choose(t,scores) {
  const p = room.pet;
  const tired=room.localNap && p.energy<=25;
  const transit=frame?.travelling && h[3]<1-(1-dt/tau[3])**150;
  const probe=!tired && sniff();
  if (tired || probe) cueClose();
  // One draw per word. A dog that came waits out the window beside its Muse.
  const drawing=cueDraw, held=!drawing && cueUntil>0 && target==='follow';
  cueDraw=false;
  if (drawing || held) {
    t.companion=true;
    t.cue=cueNow();
  }
  const eligible=drawing || (!held && h[3]>=dwellThreshold && !transit);
  let goal=target;
  if (tired) goal='bed'; // fatigue folds the body in place
  else if (pendingMeal) goal=pendingMeal.kind==='food'?'food station':'water bowl';
  else if(probe) goal=probe;
  else if (eligible) {
    // A moving goal is the zero-logit reference action. It competes
    // through the same reward gradient, without adding a tenth paper row.
    const values=scores.slice();
    if (lookahead && ticks>horizons[0]) anticipate(t,values);
    if (room.localNap) values[3]=-Infinity;
    if (t.companion) values.push(t.cue ? cueScore(t.cue) : 0);
    const peak=Math.max(...values);
    // Repeated relief can otherwise make a single station effectively
    // absorbing. Preserve exploration, excluding disabled actions.
    const mass=values.map(v=>v===-Infinity ? 0 : Math.max(.025,Math.exp((v-peak)/.2)));
    let draw=drawUnit()*mass.reduce((a,b)=>a+b);
    goal=actions[mass.findIndex(v=>(draw-=v)<0)] ?? target;
  }
  const state = latentState();
  if (pendingMeal && goal!==(pendingMeal.kind==='food'?'food station':'water bowl')) {
    pendingMeal=undefined;
    postMessage({type:'cancelSample'});
  }
  if ((tired || eligible || pendingMeal || probe) && (goal===target || !sampleMeal(goal,probe))) {
    target = goal;
    h[3] = 0;
  }
  if (drawing && goal==='follow' && target==='follow') postMessage({type:'come'});
  // A new destination or another full dwell spent choosing to stay.
  const choice = actions.indexOf(executing());
  forecasts[ticks % horizons[0]] = choice < 0 ? null : predict(h,choice,0);
  issue(state,choice);
  const last = history.at(-1);
  if (choice >= 0 && (choice<spots.length || t.companion) &&
      (drawing || !last || last.choice !== choice || ticks-last.tick >= 24)) {
    t.choice = choice;
    t.state = state;
    remember(t,t.peak);
    history.push(t);
  }
  if (pendingMeal) return;
  let mood = target==='follow'?'tagging along':moods[choice];
  if (h[23]>.62) mood='miserable';
  if (target !== lastSpot || mood !== lastMood) {
    const nap=tired && target==='bed';
    postMessage({type: 'choice', spot:nap?p.at:target, mood, nap:!!nap});
    lastSpot = target;
    lastMood = mood;
  }
}

let lastSave = 0, lastPing = 0;
function snapshot(change) {
  lastSave = Date.now();
  postMessage({type: 'save', ...(change && {change}), ...(drawState!==undefined && {drawState}), h: Array.from(h), levels: levels.slice(), saved_at: lastSave, pingAge:lastSave-lastPing, ticks, history,
    papers:{...papers,replay:diary(),stdp:timing.save()}, target, previousDistance, pulse, sensory:Array.from(sensory),
    ...(sensory.length===traces && {approach}),
    ...(cueUntil && {cueState:{until:cueUntil,trace:Array.from(cueTrace),draw:cueDraw}}),
    spikeState:timing.state(),frame,frameTick,contacts,noise,pendingMeal,
    // Outstanding forecasts belong to this trajectory. When transferring
    // a predictor to a different body, carry only its calibration history.
    issued:audit.map(a=>a.pending),
    predictor:{version:1, audit:audit.map(({errors,limit,last})=>({errors,limit,last})), weights:weights.map(w => Array.from(w)), forecasts, typical, surprise}});
}
function restore(data) {
  if (valid(data.papers)) {
    const {replay,stdp,...adapter}=data.papers;
    if(!validCore(adapter.core)) delete adapter.core;
    if(!validCue(adapter.cue)) delete adapter.cue;
    papers = adapter;
    timing.load(stdp);
    project();
  }
  if (!vector(data.h,32,1) || data.h[2] >= 1) return;
  h.set(data.h);
  // Legacy trajectories have one observation of each decision. Start
  // the filters there, never cold-start the lifetime papers or phase.
  const savedLevels = vector(data.levels,4,1) ? data.levels : data.h.slice(20,24);
  savedLevels.forEach((v,j) => levels[j]=v);
  if (count(data.ticks)) ticks = data.ticks;
  if (count(data.drawState) && data.drawState<4294967296) drawState=data.drawState;
  const c=data.cueState;
  if (count(c?.until) && c.until<=ticks+cueSpan && vector(c.trace,cueUnits,1)) {
    cueUntil=c.until;
    cueTrace.set(c.trace);
    cueDraw=c.draw===true;
  }
  if (valid(data.papers)) restoreDiary(data.papers.replay);
  if (Number.isFinite(data.pingAge)) lastPing=Date.now()-Math.max(0,Math.min(3800,data.pingAge));
  if (vector(data.sensory,traces,1)) {
    enableNose();
    if(Array.isArray(data.approach) && data.approach.length===2 && data.approach.every(validEpisode))
      approach=data.approach;
  }
  if (vector(data.sensory,sensory.length,1)) sensory.set(data.sensory);
  if (!valid(data.papers) || !timing.valid(data.papers.stdp) || !timing.resume(data.spikeState))
    timing.crossings(h.subarray(7),sensory,true);
  if (vector(data.contacts,3,1)) contacts=data.contacts;
  if (data.frame && count(data.frameTick) && data.frameTick<=ticks) {
    sense(data.frame);
    frameTick=data.frameTick;
  }
  if (Number.isFinite(data.noise?.bearing) && Number.isFinite(data.noise.level)) noise=data.noise;
  if (['food','water'].includes(data.pendingMeal?.kind) && count(data.pendingMeal.wait) &&
      count(data.pendingMeal.start) && data.pendingMeal.start<=ticks) pendingMeal=data.pendingMeal;
  const p = data.predictor;
  if (Array.isArray(p?.weights)) p.weights=p.weights.map(expandHead);
  if (p?.version === 1 && Array.isArray(p.weights) && p.weights.length === weights.length &&
      p.weights.every(w => vector(w,parameters,10) || vector(w,legacyParameters,10) || vector(w,originalParameters,10)) && Array.isArray(p.forecasts) &&
      p.forecasts.length <= horizons[0] && p.forecasts.every(f => f == null || vector(f,32,1)) &&
      vector(p.typical,32,2) && p.typical.every(v => v >= 0) &&
      Number.isFinite(p.surprise) && p.surprise >= 0 && p.surprise <= 2/.03) {
    weights.forEach((w,i) => w.set(p.weights[i]));
    if (Array.isArray(p.audit)) {
      const imported=p.audit.map((a,k)=>({...a,pending:data.issued?.[k]??[]}));
      if (validAudit(imported)) audit=imported;
    }
    forecasts = p.forecasts;
    typical = p.typical;
    surprise = p.surprise;
  }
  if (Array.isArray(data.history) && data.history.every(t =>
      count(t?.tick) && t.tick <= ticks && ticks-t.tick < horizon+600 &&
      count(t.choice) && t.choice < actions.length && Number.isFinite(t.reward) &&
      validTrace(t.cue) &&
      (!t.state || vector(t.state,32,1) || vector(t.state,61,1) || vector(t.state,67,1)) &&
      vector(t.prev,width,1) && vector(t.base,width,1e6) && vector(t.input,inputs,1e6))) {
    history = data.history;
  }
  if (actions.includes(data.target)) target = data.target;
  if (Number.isFinite(data.previousDistance)) previousDistance = data.previousDistance;
  for (const key in pulse) if (count(data.pulse?.[key])) pulse[key] = data.pulse[key];
}
let awaitingDoor = false;
onmessage = ({data}) => {
  if (data.type==='restore'||data.type==='adopt') data.papers=extendPapers(data.papers);
  if (data.type === 'restore' && !room) {
    if (Number.isInteger(data.seed)) {
      birthSeed=data.seed;
      if (!data.papers) papers=fresh();
    }
    restore(data);
    awaitingDoor = data.bootstrap === true;
    postMessage({type: 'papers', papers:{...papers,replay:diary(),stdp:timing.save()}});
  } else if (data.type === 'state') {
    observe(data.state, data.distance, data.contact);
  } else if (data.type==='sense') {
    sense(data);
  } else if (data.type==='world') {
    worldEnabled=data.on===true;
    world=undefined;
  } else if (data.type === 'save' && room) {
    train();
    snapshot();
  } else if (data.type === 'adopt' || data.type === 'reset') {
    if (data.type === 'adopt' && (!valid(data.papers) ||
        (data.papers.core!==undefined && !validCore(data.papers.core)) ||
        (data.papers.stdp!==undefined && !timing.valid(data.papers.stdp)))) {
      postMessage({type: 'invalid'});
      return;
    }
    if (data.type === 'reset') {
      papers = fresh();
      levels.fill(0);
      timing.load();
      ticks = 0;
      drawState=undefined;
      approach=[newEpisode(),newEpisode()];
      for (const key in pulse) pulse[key] = 0;
      target = room?.pet.at;
      previousDistance = distance;
      lastSpot = lastMood = undefined;
    } else {
      // Adopt learned papers. Never rehearse an imported log.
      const {replay,stdp,...adapter}=data.papers;
      if(!validCue(adapter.cue)) delete adapter.cue;
      papers=adapter;
      timing.load(stdp);
    }
    day=[];
    night=null;
    history = [];
    auxiliary = [];
    forecasts = [];
    audit=horizons.map(newAudit);
    sensory.fill(0);
    timing.crossings(h.subarray(7),sensory,true);
    frame=world=noise=pendingMeal=cueHeard=undefined;
    cueClose();
    contacts.fill(0);
    typical.fill(.25);
    surprise = 0;
    for (const w of weights) w.fill(0);
    project();
    if (room?.pet.sleeping) sleepTransition(true);
    lastPing = 0;
    snapshot(data.type);
    postMessage({type: 'loaded'});
  }
};
setInterval(() => {
  // The first real clock pulse can unlock observations without inventing
  // positions, movement or learning while the door is closed.
  if (!room) {
    if (awaitingDoor) {
      awaitingDoor = false;
      postMessage({type:'heartbeat'});
    }
    return;
  }
  if (room.pet.alive) {
    ticks++;
    integrate();
    for (const key in pulse) pulse[key] = 0;
    if (!night && ticks % 24 === 0 && train()) snapshot();
  }
  const now = Date.now();
  if (now - lastPing >= 3800) {
    postMessage({type: 'heartbeat', gauges:'full', adapter: night?.stats ?? {norm, updates: papers.updates}, surprise, trust:certificate()});
    surprise = 0;
    lastPing = now;
  }
  if (now - lastSave >= 4800) snapshot();
}, dt * 1000);
