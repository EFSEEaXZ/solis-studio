'use strict';
const speciesNames=['Рыба-клоун','Голубой хирург','Жёлтая зебрасома','Нитепёрая бабочка','Зелёный хромис','Антиас','Сержант-майор','Полосатый губан','Полосатый окунь','Рифовая акула','Горбатый кит','Манта','Зелёная черепаха','Медуза','Осьминог','Краб'];
const creature=program(attributes+camera+`
uniform mat3 pose;
uniform vec3 center;
uniform int species;
uniform float size,phase;
out vec3 world,normals,skin,local;
void main(){
  vec3 shape=pos;
  float wave=sin(phase-pos.x*4.);
  float rear=max(0.,pos.x+.18);
  if(species==9)shape.z+=rear*rear*wave*.33;
  if(species==10)shape.y+=rear*rear*wave*.31;
  if(species==11||species==12)shape.y+=pow(abs(pos.z)*1.82,2.)*wave*.216;
  if(species==13){shape.xz*=.93+.12*wave;shape.y*=1.-.086*wave;}
  if(species>=13)shape.z+=.075*sin(phase+9.*pos.x)*data.y;
  world=center+pose*shape*size;normals=pose*normal;skin=tint;local=pos;
  gl_Position=project(world);
}`,camera+lighting+`
in vec3 world,normals,skin,local;
uniform int species;
out vec4 frag;
void main(){
  vec3 normal=normalize(normals),view=normalize(eye-world);
  float rim=pow(1.-abs(dot(normal,view)),2.);
  float key=max(0.,dot(normal,normalize(sun)));
  vec2 uv=local.xy+local.z*vec2(.17,.68);
  vec3 base=skin*(.72+.45*rough(uv*3.)+.125*noise2(uv*343.));
  if(species==9&&local.x<-.134&&local.x>-.224&&abs(local.y)<.034)base*=.52+.42*smoothstep(.06,.22,abs(fract((local.x+local.y*.32)*60.)-.5));
  if(species==10&&local.y<-.02)base*=.844+.13*sin(local.z*504.);
  if(species==12&&local.y>.055)base*=1.15-.72*texture(map,local.xz*.78).b;
  vec3 color=water(base*(.56+key*.48+caustic(world)*.32+normal.y*.14)+vec3(.12,.24,.29)*rim,world);
  float alpha=1.;
  if(species==13){
    color+=skin*(.57+rim*.55)*exp(-.047*length(world-eye));alpha=.32+.52*rim;
  }
  frag=vec4(color,alpha);
}`);
function buildAnimal(kind){
  const mesh=new Mesh(),ink=[.018,.024,.03],cream=[.89,.915,.823];
  const blue=kind===9?[.31,.46,.514]:[.097,.16,.202],shell=[.38,.328,.125],amber=[.847,.263,.12];
  function lobe(center,radii,tint,segments=20){
    mesh.grid(segments,segments/2,(arc,reach)=>{
      const direction=polar(tau*arc,cos((reach-.5)*PI),sin((reach-.5)*PI));
      return [add(center,direction.map((val,idx)=>val*radii[idx])),norm(direction.map((val,idx)=>val/radii[idx])),tint,up];
    });
  }
  function stalk(path,radius,tint,flex=0){
    mesh.grid(8,16,(arc,reach)=>{
      const axis=norm(sub(path(reach+.01),path(reach-.01))),side=norm(cross(abs(axis[1])<.93?up:[1,0,0],axis));
      const radial=add(mul(side,cos(arc*tau)),mul(cross(axis,side),sin(arc*tau)));
      return [add(path(reach),mul(radial,radius*(1-.97*reach))),radial,tint,[0,reach*flex,0]];
    });
  }
  function fin(start,mid,tip,width,tint){
    mesh.grid(10,18,(arc,reach)=>{
      const spine=lerp(lerp(start,mid,reach),lerp(mid,tip,reach),reach);
      const normal=abs(tip[2])>.13?[cos(arc*tau),sin(arc*tau),0]:[cos(arc*tau),0,sin(arc*tau)];
      const point=normal.map((val,idx)=>val*width*(1-reach**1.44)*(idx===0?1:.14));
      return [add(spine,point),normal,tint,[0,0,0]];
    });
  }
  if(kind===9||kind===10){
    const whale=kind===10;
    const profile=whale?[[0,.002],[.055,.068],[.239,.112],[.45,.103],[.84,.034],[1,.009]]:
      [[0,.006],[.071,.055],[.245,.094],[.416,.082],[.65,.052],[.84,.021],[1,.004]];
    mesh.grid(56,40,(reach,arc)=>{
      const radius=curve(profile,reach)[1],dir=polar(0,0,sin(arc*tau));dir[2]=cos(arc*tau);
      dir[0]=(curve(profile,clamp(reach-.01))[1]-curve(profile,clamp(reach+.01))[1])*50.;
      return [[reach-.5,dir[1]*radius,dir[2]*radius*.81],norm(dir),lerp(blue,cream,clamp((-dir[1]-.36)*6)),[0,0,0]];
    });
    fin([whale?.093:-.07,.062,0],[.015,whale?.13:.19,0],[.071,whale?.135:.218,0],.082,blue);
    for(const side of [-1,1]){
      const socket=[whale?-.29:-.388,0,side*(whale?.084:.056)];
      lobe(socket,[.012,.011,.007],ink,12);
      stalk(reach=>[-.487+.179*reach,-.025-.021*sin(PI*reach),side*(.009+.055*reach)],.0033,ink);
      fin([-.19,-.039,side*.039],[-.11,-.069,side*.181],[whale?.16:.023,-.12,side*(whale?.36:.263)],.079,blue);
      fin([.369,0,0],[.424,whale?0:.082*side,whale?.1*side:0],[.569,whale?0:side>0?.193:-.114,whale?.186*side:0],.054,blue);
    }
  }else if(kind===11){
    mesh.grid(38,40,(along,across)=>{
      const lateral=across-.5,edge=abs(lateral)*2;
      return [[-.245+.46*along*(1-edge)+edge*.213,sin(along*PI)*.057*(1-edge),lateral],[0,1,lateral*.3],blue,[0,0,0]];
    });
    lobe([-.067,.012,0],[.205,.045,.127],blue);
    for(const side of [-1,1]){
      stalk(reach=>[-.18-reach*.17,.017+.051*reach*reach,side*.082],.028,blue);
      lobe([-.21,.028,side*.082],[.015,.012,.012],ink,10);
    }
    stalk(reach=>[.067+reach*.57,-.071*reach,0],.016,blue);
  }else if(kind===12){
    lobe([0,.023,0],[.343,.149,.253],shell,40);lobe([-.38,.015,0],[.147,.08,.093],shell);
    for(const side of [-1,1]){
      fin([-.21,0,.137*side],[-.34,.01,.338*side],[-.048,-.105,.54*side],.103,shell);
      fin([.217,-.015,.129*side],[.283,-.04,.25*side],[.362,-.065,.29*side],.078,shell);
      lobe([-.458,.041,.071*side],[.022,.022,.013],ink,12);
    }
  }else if(kind===13){
    const glow=[.21,.974,1.];
    mesh.grid(48,18,(arc,reach)=>{
      const radius=.297*sin(1.89*reach)*(1+.032*cos(arc*tau*16));
      return [polar(arc*tau,radius,.238*cos(1.89*reach)),polar(arc*tau,radius,.238*cos(1.89*reach)),glow,[0,0,0]];
    });
    for(let idx=0;idx<16;idx++)stalk(reach=>polar(idx*2.4+reach*.34,.184+.036*sin(9*reach+idx),-.045-(.39+.24*sin(idx))*reach),.013,glow,.87);
  }else{
    const crab=kind===15;
    lobe([0,.149,0],crab?[.26,.137,.33]:[.256,.29,.239],amber);
    for(const side of [-1,1]){
      lobe([-.196,.226,.128*side],[.046,.052,.047],ink,12);
      for(let idx=0;idx<4;idx++){
        const angle=side*(.45+idx*.73);
        stalk(reach=>polar(angle+.38*sin(reach*6),.135+reach*.403,.14*(1-reach)+(crab?.126:-.046)*sin(reach*PI)),crab?.035:.081,amber,.64);
      }
      if(crab)lobe([-.354,.125,.312*side],[.136,.088,.078],amber,16);
    }
  }
  return mesh.upload();
}
const wildlife=Array.from({length:7},(_,idx)=>buildAnimal(idx+9));
const shoal=[];
function spawn(kind,center,size,heading=1){
  const speed=kind===10?1.46:kind===13?.081:kind>13?.128:kind===9?1.19:.34+size*.16;
  const cover=kind<9?findCover(center,size):null;
  shoal.push({kind,center,home:center.slice(),cover,size,speed,heading,velocity:[speed*heading,0,0],phase:rand(0,tau),mode:'В движении'});
}
function findCover(home,size){
  let best=10,refuge=null;
  for(const {center,radii} of nearby(home[0],home[2])){
    if(center[1]>sea)continue;
    const offset=sub(home,center),distance=hypot(...offset);
    if(distance>=best)continue;
    const angle=Math.atan2(offset[2],offset[0]);
    const east=center[0]+cos(angle)*(radii[0]+.44*size);
    const north=center[2]+sin(angle)*(radii[2]+.44*size);
    const level=coast(east,north)+.33*size;
    if(level>sea-.68)continue;
    best=distance;refuge=[east,level,north];
  }
  return refuge;
}
function steerAroundRocks(animal,course){
  const {center,size,velocity}=animal;
  const clearance=min(1.82,size*.23+.07);
  const probe=add(center,mul(velocity,.58));
  for(const obstacle of nearby(probe[0],probe[2])){
    const offset=sub(probe,obstacle.center),axes=obstacle.radii;
    if(abs(offset[1])>axes[1]+clearance)continue;
    const relative=offset.map((value,axis)=>value/(axes[axis]+clearance));
    const distance=hypot(...relative);
    if(distance>=1.14)continue;
    const out=norm(relative.map((value,axis)=>value/(axes[axis]+clearance)));
    course=add(course,mul(out,(1.14-distance)*5-min(0,dot(course,out))));
  }
  return course;
}
function stock(){
  spawn(0,[-1.79,3.29,3.74],1.35);spawn(0,[-2.44,2.45,2.67],.91);
  spawn(1,[2.11,4.24,2.08],1.88,-1);spawn(3,[.88,2.37,2.6],1.11,-1);spawn(2,[-3.06,4.77,1.07],1.23);
  spawn(12,[.75,5.62,-4.8],2.39,-1);spawn(11,[-1,4.13,-9],4.21);
  for(const [east,north] of [[0,-3],[-42,-4],[38,-6],[-13,26],[-2,-22],[6,-66],[-35,-108],[44,-98],[70,-59],[-67,-53]]){
    const floor=coast(east,north),abyss=floor<-32;
    for(let idx=0;idx<36;idx++){
      const across=east+rand(-7,7),deep=north+rand(-6,3),level=coast(across,deep);
      if(level>7)continue;
      const kind=abyss&&idx%3===0?13:idx<18?4:idx<26?5:idx%9;
      const center=[across,min(7,level+(abyss?rand(1.2,10):rand(1.04,6.71))),deep];
      spawn(kind,center,kind===13?rand(.6,2.31):rand(.24,.74),idx<18?1:-1);
    }
    for(const kind of [14,15])spawn(kind,[east+rand(-1,1),floor+.03,north],.65);
    if(!abyss)spawn(12,[east+2,floor+2.23,north-5],1.67);
    if(floor<2)spawn(9,[east-8,floor+4.64,north-6],3.27);
    if(abyss)spawn(10,[east+2,floor+12,north-9],14.8,-1);
  }
  spawn(10,[19,-12,-61],13.68,-1);spawn(11,[-44,3,-6],3.68);
  spawn(10,[4,-59,-76],13.8);spawn(11,[-5,-7,-29],2.1);
  for(let idx=0;idx<28;idx++)spawn(13,[rand(-44,-27),rand(-91,-83),rand(-118,-102)],rand(.65,2.64),idx%2?1:-1);
}
function updateLife(step){
  const sharks=shoal.filter(animal=>animal.kind===9);
  for(const animal of shoal){
    const {kind,home,phase,center,size,speed,heading}=animal;
    const range=hypot(...sub(center,origin));
    if(range>78)continue;
    const angle=phase+time*(kind>12?.18:.121),reach=kind===10?19:kind===9?12:kind>=13?1.8:3.81;
    const goal=add(home,[reach*heading*sin(angle),.54*cos(angle*2.6),reach*.49*cos(angle)]);
    animal.mode='В движении';
    if(kind<9&&sin(angle*.78)>.7){goal[1]=coast(goal[0],goal[2])+.55;animal.mode='Ищет корм'}
    if(kind<9&&kind!==4&&(hour<5||hour>20)){
      if(animal.cover)goal.splice(0,3,...animal.cover);
      else goal[1]=coast(home[0],home[2])+.38;
      animal.mode=hypot(...sub(goal,center))<.68?'В укрытии':'Ищет укрытие';
    }
    if(kind===9){
      let nearest=10;
      for(const prey of shoal){
        if(prey.kind>=9)continue;
        const distance=hypot(...sub(prey.center,center));
        if(distance<nearest){nearest=distance;goal.splice(0,3,...prey.center);animal.mode='Преследует добычу'}
      }
    }
    let course=norm(sub(goal,center));
    if(kind<9){
      const danger=sharks.find(shark=>hypot(...sub(shark.center,center))<3.6);
      if(danger||range<1.58+size*.6){
        course=mul(norm(sub(center,danger?danger.center:origin)),2.55);animal.mode='Испугана';
      }
    }
    course=steerAroundRocks(animal,course);
    if(kind>=14)course[1]=0;
    animal.velocity=lerp(animal.velocity,mul(course,speed),1-exp(-step*(kind===10?.45:1.24)));
    animal.center=add(center,mul(animal.velocity,step));
    const floor=coast(animal.center[0],animal.center[2]);
    if(floor>sea-.27-size*.43){
      animal.center=center;animal.velocity=mul(norm(sub(home,center)),speed);
    }else animal.center[1]=kind>=14?floor+.028:clamp(animal.center[1],floor+size*.24,sea-.27-size*.19);
    animal.beat=phase+time*(kind<9?4.61:kind===9?2.05:1.42);
    const tail=norm(mul(animal.velocity,-1)),side=norm(cross(tail,up));
    animal.pose=[...tail,...cross(side,tail),...side];
  }
}
function drawLife(){
  const small=bindCamera(fishShader);
  for(const animal of shoal){
    const {kind,center,size,pose,beat}=animal;
    if(kind>8||!pose||hypot(...sub(center,origin))>[18,32,44][quality])continue;
    drawFish(small,kind,center,size,pose,beat,0);
  }
  const loc=bindCamera(creature);
  for(const animal of shoal){
    const {kind,center,size,pose,beat}=animal;
    if(kind<9||!pose||hypot(...sub(center,origin))>58)continue;
    gl.uniform3fv(loc.center,center);gl.uniform1f(loc.size,size);gl.uniform1i(loc.species,kind);
    gl.uniform1f(loc.phase,beat);gl.uniformMatrix3fv(loc.pose,false,pose);wildlife[kind-9]();
  }
}
