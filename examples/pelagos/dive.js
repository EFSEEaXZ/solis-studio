'use strict';
const ui=id=>document.getElementById(id);
let yaw=0,pitch=-.04,zoom=1;
const routes=[
  ['Коралловый риф',0,3.65,9,0],['Лес ламинарии',-43,2,8,0],['Бирюзовая лагуна',-13,6.8,29,-.17],
  ['Грот в каньоне',-5.93,-5.64,-21,0],['Затонувший корабль',28,5.4,1,.94],['Синяя впадина',4,-51,-60,.04],
  ['Светящиеся сады',-35,-82,-97,0],['Вулканические жерла',44,-79,-89,0],['Берег острова',5,10.1,32,2.9]
];
const keys=new Set(),tablet=ui('tablet'),stick=ui('stick');
let velocity=[0,0,0],pad=[0,0],pointer=null,land=false,foam=0,shifting=0,lastNotice,active=false;
function zone(){
  if(land)return 'Остров · Берег';
  if(origin[1]>=waveHeight(origin[0],origin[2]))return 'Поверхность';
  const [east,height,north]=origin;
  if(height<-50)return routes[east>23?7:east<-13?6:5][0];
  if(north<-20&&abs(east)<14)return routes[3][0];
  if(east<-24)return routes[1][0];
  if(east>22&&north<10)return routes[4][0];
  if(north>16)return routes[2][0];
  return routes[0][0];
}
function notice(text){
  clearTimeout(lastNotice);ui('notice').textContent=text;
  lastNotice=setTimeout(()=>ui('notice').textContent='',2400);
}
function move(step){
  const across=Number(keys.has('KeyD'))-Number(keys.has('KeyA'))+pad[0];
  const ahead=Number(keys.has('KeyW'))-Number(keys.has('KeyS'))-pad[1];
  const vertical=Number(keys.has('Space'))-Number(keys.has('KeyC')||keys.has('ControlLeft'));
  const sprint=keys.has('ShiftLeft')||keys.has('ShiftRight');
  const surface=waveHeight(origin[0],origin[2]);
  land=coast(origin[0],origin[2])>sea-.98;
  const gaze=land?0:pitch;
  const drive=[cos(yaw)*across+sin(yaw)*ahead*cos(gaze),sin(gaze)*ahead+vertical,
    sin(yaw)*across-cos(yaw)*ahead*cos(gaze)];
  const target=mul(drive,(sprint?8.5:3.34)/max(1,hypot(...drive)));
  if(!land){
    target[0]+=.063*sin(time*.37+origin[2]*.37);
    target[2]+=.076*cos(time*.19+origin[0]*.18);
    if(!vertical)target[1]+=.028*sin(time*1.4)+(origin[1]>surface-.21?.47:0);
  }
  velocity=lerp(velocity,target,1-exp(-step*(land?9:3.8)));
  const previous=origin;
  origin=add(origin,mul(velocity,step));
  for(const obstacle of nearby(origin[0],origin[2])){
    const {center,radii}=obstacle;
    if(abs(origin[0]-center[0])>radii[0]+.21||abs(origin[2]-center[2])>radii[2]+.21)continue;
    const rel=sub(origin,center),penetration=hypot(...rel.map((value,idx)=>value/(radii[idx]+.19)));
    if(penetration<1)origin=add(center,mul(rel,1/max(.00001,penetration)));
  }
  origin[0]=clamp(origin[0],-219,219);origin[2]=clamp(origin[2],-219,219);
  const floor=coast(origin[0],origin[2]);
  land=floor>sea-.98;
  if(land)origin[1]=floor+1.64+.04*sin(time*8)*clamp(hypot(...velocity));
  else origin[1]=clamp(origin[1],floor+.52,waveHeight(origin[0],origin[2])+.51);
  if(origin[1]>=surface&&previous[1]<surface)foam=1;
  foam=max(0,foam-step*.24);
  shifting=mix(shifting,origin[1]-floor<1.36&&!land?clamp(hypot(...velocity)*.47):0,1-exp(-step*2.46));
}
function visit(idx){
  const [name,east,level,north,heading]=routes[idx];
  origin=[east,max(level,coast(east,north)+.86),north];velocity=[0,0,0];yaw=heading;pitch=[-.04,-.04,-.18,-.42,-.22,-.48,-.54,-.62,.24][idx];zoom=1;
  lamp=idx===3||idx===5||idx===7;ui('torch').setAttribute('aria-pressed',lamp);
  tablet.close();notice(name);move(0);
}
const glyphs={
  audio:'<path d="M3 9h4l5-4v14l-5-4H3ZM16 8q4 4 0 8M19 5q7 7 0 14"/>',
  silent:'<path d="M3 9h4l5-4v14l-5-4H3ZM16 9l6 6M22 9l-6 6"/>',
  options:'<path d="M3 6h4m4 0h10M3 12h10m4 0h4M3 18h4m4 0h10"/><circle cx="9" cy="6" r="2"/><circle cx="15" cy="12" r="2"/><circle cx="9" cy="18" r="2"/>',
  chart:'<path d="M3 5l6-2 6 3 6-2v15l-6 2-6-3-6 2ZM9 3v15M15 6v15"/>',
  torch:'<path d="M5 3h14v4l-4 5v9H9v-9L5 7ZM5 7h14M9 12h6M12 15v2"/>',
  scan:'<path d="M3 8V4h5m8 0h5v4M3 16v4h5m8 0h5v-4M2 12h20"/><circle cx="12" cy="12" r="4"/>',
  photo:'<rect x="2" y="6" width="20" height="14" rx="3"/><path d="M7 6l2-3h6l2 3"/><circle cx="12" cy="13" r="4"/>'
};
function glyph(id){return `<svg viewBox="0 0 24 24" aria-hidden="true">${glyphs[id]}</svg>`}
for(const id of ['audio','options','chart','torch','scan','photo']){
  ui(id).innerHTML=glyph(id==='audio'?'silent':id);ui(id).setAttribute('aria-label',ui(id).title);
}
for(const [idx,button] of Array.from(ui('tools').children).entries())button.dataset.key=['Tab','F','E','P'][idx];
const music=new Audio(asset('deeper.mp3')),hydrophone=new Audio(asset('glacier.mp3')),surf=new Audio(asset('surf.mp3'));
const tracks=[music,hydrophone,surf];
for(const track of tracks)track.loop=true;
let sounding=false;
function mixSound(){
  const distance=clamp((sea-origin[1])/70),level=Number(ui('sounds').value)*.01;
  const openAir=clamp((origin[1]-waveHeight(origin[0],origin[2])+.38)*1.36);
  music.volume=Number(ui('score').value)*.01*(1-.29*(openAir+distance));
  hydrophone.volume=level*(.63+.36*distance)*(1-.96*openAir);
  surf.volume=level*(.31+.31*storm)*mix(.14*exp(-distance*34),1,openAir);
  music.playbackRate=.988-distance*.074;
}
async function sound(){
  sounding=!sounding;mixSound();
  if(sounding){
    try{await Promise.all(tracks.map(track=>track.play()))}
    catch{tracks.forEach(track=>track.pause());sounding=false;notice('Браузер не разрешил воспроизведение')}
  }else tracks.forEach(track=>track.pause());
  ui('audio').innerHTML=glyph(sounding?'audio':'silent');ui('audio').setAttribute('aria-pressed',sounding);
}
function clockText(){
  const minutes=Math.floor(hour*60);
  return `${String(Math.floor(minutes/60)).padStart(2,'0')}:${String(minutes%60).padStart(2,'0')}`;
}
const marks=Array.from({length:25},()=>ui('scale').appendChild(document.createElement('span')));
function instruments(){
  const depth=max(0,sea-origin[1]),bearing=((yaw*180/PI)%360+360)%360;
  ui('meters').textContent=depth.toFixed(1).replace('.',',');ui('zone').textContent=zone();
  ui('hour').textContent=clockText();ui('celsius').textContent=(27-depth*.17+sin(hour*PI/12-2)).toFixed(1).replace('.',',')+' °C';
  ui('direction').textContent=String(Math.round(bearing)%360).padStart(3,'0')+'°';
  marks.forEach((mark,index)=>{
    const tick=Math.floor(bearing/5)-12+index,angle=(tick*5+360)%360;
    mark.style.left=50+(tick*5-bearing)*.91+'%';
    mark.textContent=angle%45?'':['С','СВ','В','ЮВ','Ю','ЮЗ','З','СЗ'][angle/45];
  });
  if(sounding)mixSound();
}
function panel(routes){
  document.exitPointerLock?.();keys.clear();
  ui('routes').hidden=!routes;ui('prefs').hidden=routes;ui('pageTitle').textContent=routes?'Точки погружения':'Параметры';
  ui('day').value=hour;ui('mark').textContent=clockText();tablet.showModal();
}
routes.forEach(([name,east,height,north],idx)=>{
  const button=document.createElement('button');button.innerHTML=`${name}<small>${max(0,Math.round(sea-height))} м &nbsp; ↗</small>`;
  button.onclick=()=>visit(idx);ui('routes').append(button);
});
ui('day').oninput=event=>{hour=Number(event.target.value);ui('mark').textContent=clockText();instruments();render()};
ui('detail').onchange=event=>{quality=event.target.selectedIndex;resize();render()};
ui('skyMode').onchange=event=>{weather=event.target.selectedIndex;storm=weather===2?1:0;render()};
ui('score').oninput=ui('sounds').oninput=mixSound;
ui('audio').onclick=sound;ui('chart').onclick=()=>panel(true);ui('options').onclick=()=>panel(false);
ui('close').onclick=()=>tablet.close();
ui('torch').onclick=()=>{lamp=!lamp;ui('torch').setAttribute('aria-pressed',lamp)};
let readingTimer;
ui('scan').onclick=()=>{
  const forward=mul(frame.slice(6),-1);let target=null,best=.142;
  for(const animal of shoal){
    const delta=sub(animal.center,origin),range=hypot(...delta);
    if(range>26||dot(delta,forward)<0)continue;
    const error=hypot(...cross(delta,forward))/range-animal.size*.36/range;
    if(error<best){target=animal;best=error}
  }
  if(!target)return notice('Наведите прицел на животное');
  const output=ui('reading');output.hidden=false;
  output.innerHTML=`<b>${speciesNames[target.kind]}</b><br>${target.mode} · ${hypot(...sub(origin,target.center)).toFixed(1)} м`;
  clearTimeout(readingTimer);readingTimer=setTimeout(()=>output.hidden=true,4100);
};
ui('photo').onclick=()=>{
  render();const link=document.createElement('a');link.download=`Pelagos-${Date.now()}.png`;
  link.href=canvas.toDataURL('image/png');link.click();notice('Кадр сохранён без приборов');
};
function look(horizontal,vertical){
  yaw+=horizontal*.003/zoom;pitch=clamp(pitch-vertical*.003/zoom,-1.54,1.54);
}
function begin(){
  if(active)return;active=true;ui('guide').style.opacity=0;
  if(!ui('audio').hasAttribute('aria-pressed'))sound();
}
canvas.onpointerdown=event=>{
  begin();canvas.setPointerCapture(event.pointerId);pointer=[event.clientX,event.clientY];
  if(event.pointerType==='mouse'&&canvas.requestPointerLock)canvas.requestPointerLock()?.catch(()=>{});
};
document.onmousemove=event=>{if(document.pointerLockElement)look(event.movementX,event.movementY)};
canvas.onpointermove=event=>{
  if(!pointer||document.pointerLockElement)return;
  look(event.clientX-pointer[0],event.clientY-pointer[1]);pointer=[event.clientX,event.clientY];
};
canvas.onpointerup=canvas.onpointercancel=()=>pointer=null;
canvas.onwheel=event=>zoom=clamp(zoom*Math.exp(-event.deltaY*.00089),.81,3.71);
const hotkeys={KeyM:'audio',KeyF:'torch',KeyE:'scan',KeyP:'photo',Tab:'chart',Escape:'options'};
addEventListener('keydown',event=>{
  if(tablet.open||event.altKey||event.ctrlKey||event.metaKey)return;
  if(event.code==='Tab'||event.code==='Space')event.preventDefault();
  if(event.repeat)return;
  if(hotkeys[event.code])ui(hotkeys[event.code]).click();
  else if(event.code==='KeyH')ui('hud').hidden=!ui('hud').hidden;
  else if(event.code==='KeyR')visit(0);
  else{keys.add(event.code);begin()}
});
addEventListener('keyup',event=>keys.delete(event.code));addEventListener('blur',()=>{keys.clear();pointer=null;pad=[0,0]});
for(const [name,key] of [['rise','Space'],['sink','KeyC']]){
  ui(name).onpointerdown=event=>{ui(name).setPointerCapture(event.pointerId);keys.add(key);begin()};
  ui(name).onlostpointercapture=()=>keys.delete(key);
}
stick.onpointerdown=event=>{stick.setPointerCapture(event.pointerId);begin();stick.onpointermove(event)};
stick.onpointermove=event=>{
  if(!stick.hasPointerCapture(event.pointerId))return;
  const rect=stick.getBoundingClientRect();pad=[clamp((event.clientX-rect.left-49)/32,-1,1),clamp((event.clientY-rect.top-49)/32,-1,1)];
  stick.firstChild.style.transform=`translate(${pad[0]*29}px,${pad[1]*29}px)`;
};
stick.onlostpointercapture=()=>{pad=[0,0];stick.firstChild.style.transform=''};
function resize(){
  const ratio=min(devicePixelRatio,1.65,Math.sqrt([840000,1800000,3800000][quality]/(innerHeight*innerWidth)));
  canvas.width=Math.floor(innerWidth*ratio);canvas.height=Math.floor(innerHeight*ratio);
  gl.viewport(0,0,canvas.width,canvas.height);
}
function render(){
  castShadows();
  const forward=[sin(yaw)*cos(pitch),sin(pitch),-cos(yaw)*cos(pitch)],right=norm(cross(forward,up));
  frame=[...right,...cross(right,forward),...mul(forward,-1)];
  const aspect=innerWidth/innerHeight,fov=1.69*zoom*clamp(aspect/1.19,.64,1);
  lens=[fov/aspect,fov];
  gl.clear(gl.DEPTH_BUFFER_BIT);gl.disable(gl.BLEND);gl.disable(gl.DEPTH_TEST);
  bindCamera(sky);gl.drawArrays(gl.TRIANGLES,0,3);
  gl.enable(gl.DEPTH_TEST);bindCamera(reefShader);drawReef();
  gl.enable(gl.BLEND);gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
  bindCamera(waveShader);waves();
  drawLife();drawEffects();
}
addEventListener('resize',resize);
let last=0;
function tick(stamp){
  const elapsed=last?max(0,(stamp-last)/1000):0;last=stamp;
  if(!tablet.open&&!document.hidden){
    const step=min(.13,elapsed);time+=step;hour=(hour+elapsed*.02)%24;
    if(!weather)storm=clamp((sin(hour*1.45+3)-.52)*2.1);
    move(step);updateLife(step);instruments();render();
  }
  requestAnimationFrame(tick);
}
document.addEventListener('visibilitychange',()=>last=0);
async function start(){
  await ready;growWorld();stock();resize();tick(performance.now());ui('load').hidden=true;
}
start().catch(error=>{ui('load').textContent=error.message;throw error});
