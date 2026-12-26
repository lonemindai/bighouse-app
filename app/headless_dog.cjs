// Local worker for frontdoor_client.py brain. JSON lines, one response per step.
// Only execute the bundled page's worker. The Python parent owns credentials and HTTP.
'use strict';
const fs = require('node:fs');
const vm = require('node:vm');
const readline = require('node:readline');
function assets() {
  const read = file => fs.readFileSync(__dirname + '/' + file, 'utf8');
  if (fs.existsSync(__dirname + '/spots.json'))
    return {source:read('dog-brain.js'), spots:JSON.parse(read('spots.json'))};
  const html = read('room.html');
  const source = html.split('<script type="text/plain" id="dog-brain">')[1].split('</script>')[0];
  const {spots} = JSON.parse(html.match(/^const house = (.*); \/\/ __HOUSE__$/m)[1]);
  return {source, spots};
}
const {source,spots} = assets();
let tick, state, skill, servings, output;
function postMessage(msg) {
  if (msg.type === 'heartbeat') {
    output.push({type:'dog',body:{heartbeat:true, adapter:msg.adapter, gauges:msg.gauges}});
  } else if (msg.type === 'come' && state.pet.alive && !state.pet.sleeping) {
    output.push({type:'dog',body:{come:true}});
  } else if (msg.type === 'choice' && state.pet.alive && !state.pet.sleeping) {
    if (msg.nap) output.push({type:'rest'});
    else if ((msg.spot !== state.pet.at || state.came) && msg.spot !== 'follow' && msg.spot !== 'bed')
      output.push({type:'dog',body:{spot:msg.spot}});
  } else if (msg.type === 'save') {
    const {type,papers,...brain} = msg;
    brain.gaitSkill = skill;
    output.push({type,data:structuredClone({brain,papers,servings})});
  }
}
const context = vm.createContext({postMessage,setInterval(fn,ms){
  if (tick || ms !== 1000/6) throw Error('Unexpected worker clock');
  tick = fn;
}});
vm.runInContext(source,context);
const send = data => context.onmessage({data});
function observe(next) {
  const {pet,bowl,water_ready,last_action_at,avatar_pos} = next;
  const [x,z] = next.dog_pos || spots[pet.at];
  const last_action = /^you (flick|stroke|pet the dog|yell|put a meal|get the ball)/.test(next.last_action)
    ? next.last_action : '';
  if (state && (last_action_at !== state.last_action_at || next.last_action !== state.last_action)) {
    if (last_action.startsWith('you put a meal')) servings[0]=Date.now();
    if (next.last_action.startsWith('you fill the water')) servings[1]=Date.now();
  }
  Object.assign(spots, next.spots);
  const sounds=(next.sounds||[]).filter(e=>state?.avatar_pos && e.seq>(state.sound_seq||0));
  if(sounds.length) send({type:'sense',rays:[],motion:[0,0,0,0,0,0],paws:[0,0,0,0],
    taste:[null,null],sounds:sounds.map(e=>e.hearing)});
  state=next;
  // No rendered body. Use the engine's named spot and leave continuous following off.
  send({type:'state',distance:Math.hypot(avatar_pos[0]-x,avatar_pos[1]-z),
    state:{pet,spots:next.spots,bowl:next.carrying_bowl==="food"?0:bowl,water_ready:next.carrying_bowl!=="water"&&water_ready,last_action,last_action_at,localNap:true,companion:false,out:!!next.out}});
}
readline.createInterface({input:process.stdin}).on('line',line=>{
  const packet=JSON.parse(line);
  output=[];
  if (packet.init) {
    const {brain,papers,servings:times}=packet.data || {};
    skill=brain?.gaitSkill ?? 0;
    servings=times ?? [Date.now(),Date.now()];
    // Without an initial observation the worker must request entry on its first tick.
    send({...brain,type:'restore',seed:packet.seed,papers,bootstrap:!packet.initial?.state});
    state=packet.initial?.state;
    if (state) send(packet.initial);
  } else if (packet.save) {
    send({type:'save'});
  } else {
    if (packet.state) observe(packet.state);
    tick();
  }
  process.stdout.write(JSON.stringify(output)+'\n');
});
