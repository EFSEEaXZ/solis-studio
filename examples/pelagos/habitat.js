const reef=new Mesh(),batches=[],barriers=[],vents=[];
const barrierGrid=new Map();
function nearby(east,north){
  return barrierGrid.get(Math.floor(east/8)*128+Math.floor(north/8))??[];
}
function indexBarriers(){
  for(const obstacle of barriers){
    const {center,radii}=obstacle;
    const halfWidth=radii[0]+3,halfLength=radii[2]+3;
    for(let col=Math.floor((center[0]-halfWidth)/8);col<=Math.floor((center[0]+halfWidth)/8);col++){
      for(let row=Math.floor((center[2]-halfLength)/8);row<=Math.floor((center[2]+halfLength)/8);row++){
        const cell=col*128+row;
        if(!barrierGrid.has(cell))barrierGrid.set(cell,[]);
        barrierGrid.get(cell).push(obstacle);
      }
    }
  }
}
const shadowPass=program(attributes+shadowSpace+`
void main(){gl_Position=vec4(sunSpace(pos),1.);}`,`void main(){}`);
const shadowBuffer=gl.createFramebuffer(),shadowTexture=gl.createTexture();
const shadowSize=1536;
gl.activeTexture(gl.TEXTURE9);gl.bindTexture(gl.TEXTURE_2D,shadowTexture);
gl.texStorage2D(gl.TEXTURE_2D,1,gl.DEPTH_COMPONENT24,shadowSize,shadowSize);
gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);
gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_COMPARE_MODE,gl.COMPARE_REF_TO_TEXTURE);
gl.bindFramebuffer(gl.FRAMEBUFFER,shadowBuffer);
gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.DEPTH_ATTACHMENT,gl.TEXTURE_2D,shadowTexture,0);
gl.drawBuffers([gl.NONE]);gl.readBuffer(gl.NONE);
const shadowsAvailable=gl.checkFramebufferStatus(gl.FRAMEBUFFER)===gl.FRAMEBUFFER_COMPLETE;
gl.bindFramebuffer(gl.FRAMEBUFFER,null);
let shadowHour=-1,shadowOrigin=[0,0,0],shadowBasis=frame,shadowStrength=0;
function castShadows(){
  const arc=(hour-6)*PI/12;
  shadowStrength=quality&&shadowsAvailable?clamp(sin(arc)*3)*(1-storm*.69)*clamp((origin[1]+29)/25):0;
  if(!shadowStrength||abs(shadowHour-hour)<.063&&hypot(...sub(shadowOrigin,origin))<6)return;
  shadowHour=hour;shadowOrigin=origin.slice();
  const down=norm([cos(arc)*.92,-sin(arc),.39]),side=norm(cross(up,down));
  shadowBasis=[...side,...cross(down,side),...down];
  gl.bindFramebuffer(gl.FRAMEBUFFER,shadowBuffer);gl.viewport(0,0,shadowSize,shadowSize);
  gl.enable(gl.DEPTH_TEST);gl.clear(gl.DEPTH_BUFFER_BIT);
  gl.enable(gl.POLYGON_OFFSET_FILL);gl.polygonOffset(1.35,2);
  const loc=shadowPass.use();
  gl.uniformMatrix3fv(loc.shadeBasis,false,shadowBasis);gl.uniform3fv(loc.shadeOrigin,shadowOrigin);
  for(const batch of batches)if(hypot(...sub(batch.center,origin))<batch.radius+38)batch.draw();
  gl.disable(gl.POLYGON_OFFSET_FILL);gl.bindFramebuffer(gl.FRAMEBUFFER,null);
  gl.viewport(0,0,canvas.width,canvas.height);
}
function flushReef(){
  if(!reef.vertices.length)return;
  const low=[Infinity,Infinity,Infinity],high=mul(low,-1);
  for(let offset=0;offset<reef.vertices.length;offset+=12){
    for(let axis=0;axis<3;axis++){
      low[axis]=min(low[axis],reef.vertices[offset+axis]);high[axis]=max(high[axis],reef.vertices[offset+axis]);
    }
  }
  batches.push({center:lerp(low,high,.5),radius:hypot(...sub(high,low))*.5,draw:reef.upload()});
}
function drawReef(){
  const far=origin[1]>sea?230:[32,55,80][quality];
  for(const batch of batches){
    const relative=sub(batch.center,origin),distance=-dot(relative,frame.slice(6)),margin=batch.radius*1.6;
    if(distance+margin<0||distance-margin>far)continue;
    if(abs(dot(relative,frame.slice(0,3)))>max(0,distance)/lens[0]+margin)continue;
    batch.draw();
  }
}
const polar=(angle,radius,height)=>[cos(angle)*radius,height,sin(angle)*radius];
const sandy=[.94,.86,.69];
function stone(center,radii,hue,steps=16,distort=.16,material=1){
  if(material===1&&max(...radii)>.64)barriers.push({center,radii:mul(radii,.94)});
  const salt=rand(0,100);
  function surface(angle,pitch){
    const [east,high,north]=polar(angle,cos(pitch),sin(pitch));
    const waviness=.72*sin(east*4+north*3+salt)*sin(high*5-salt)+.36*cos(9*north+5*high+salt)+.16*sin(17*east-17*high);
    return [east,high,north].map((component,idx)=>component*radii[idx]*(1+distort*waviness));
  }
  reef.grid(steps,steps/2,(arc,level)=>{
    const angle=arc*tau,pitch=(level-.5)*3.14157;
    const point=surface(angle,pitch);
    const direction=norm(cross(sub(surface(angle,pitch+.016),point),sub(surface(angle+.016,pitch),point)));
    return [add(center,point),direction,hue,[material,.53+.52*level,0]];
  });
}
function limb(root,end,startWidth,endWidth,startColor,endColor,wag=0,sides=6){
  const axis=norm(sub(end,root)),right=norm(cross(axis,abs(axis[1])>.96?[1,0,0]:up)),face=cross(right,axis);
  reef.grid(sides,1,(arc,level)=>{
    const angle=tau*arc,radial=add(mul(right,cos(angle)),mul(face,sin(angle)));
    const point=add(level?end:root,mul(radial,level?endWidth:startWidth));
    return [point,add(radial,mul(axis,level?.33:.02)),level?endColor:startColor,[2,1,wag*level]];
  });
}
const palette=[[1,.225,.123],[.99,.48,.18],[.82,.28,.49],[.482,.298,.764],[.185,.64,.594],[.724,.75,.38]];
function staghorn(base,size,hue,fan=false,distant=false){
  const angle=rand(-.32,.32),shade=mul(hue,rand(.54,.84));
  const tip=lerp(hue,[1,.872,.716],.57);
  function grow(root,heading,span,width,depth){
    const end=add(root,mul(heading,span));
    const hueHere=depth>1?shade:hue;
    limb(sub(root,mul(heading,width*.48)),end,width,width*.71,hueHere,depth?hueHere:tip,0,distant?4:6);
    if(depth===0){
      if(!distant)limb(end,add(end,mul(heading,width*.73)),width*.73,width*.19,tip,tip);
      return;
    }
    const branches=!distant&&rand()<.53?3:2;
    for(let branch=0;branch<branches;branch++){
      const spread=branch===0?rand(-.21,.21):rand(.44,1.16)*(branch===1?1:-1);
      const next=norm([heading[0]+spread,heading[1]+rand(-.08,.47),fan?angle*heading[0]+rand(-.11,.11):heading[2]+rand(-.85,.85)]);
      grow(lerp(root,end,branch?rand(.48,.98):1),next,span*rand(.56,.885),width*.72,depth-1);
    }
  }
  const count=fan?8:distant?5:10;
  for(let branch=0;branch<count;branch++){
    const spread=branch*2.4;
    const dir=fan?[branch/count*2.4-1.07,rand(.38,.94),angle*(branch/count-.5)]:polar(spread,rand(.17,.89),rand(.33,1.16));
    grow(base,norm(dir),size*rand(.26,.445),size*(fan?.031:.062),distant?2:fan?4:3);
  }
}
function plates(root,scale,hue){
  const groups=8;
  for(let idx=0;idx<groups;idx++){
    const angle=idx*2.4,rad=scale*rand(.36,.78)*(1-idx*.043);
    const center=add(root,polar(angle,scale*rand(.14,.49),idx*.067*scale));
    const edge=lerp(hue,[1,.89,.59],.62);
    reef.grid(48,9,(arc,reach)=>{
      const theta=arc*tau;
      const ripple=.099*sin(theta*6+angle)+.055*cos(theta*11+angle)+.016*sin(theta*22);
      const lift=reach*reach*(.234+ripple)+reach*.22*cos(theta-angle);
      const pos=add(center,polar(theta,rad*reach*(1+ripple),rad*lift));
      return [pos,polar(theta,-reach*.55,1),reach>.97?edge:hue,[2,.47+.56*reach,0]];
    });
  }
}
function anemone(center,size,hue,count=94){
  const color=lerp(hue,[1,.89,.684],.68);
  for(let idx=0;idx<count;idx++){
    const angle=idx*2.39996,spread=sqrt(idx/count),offset=rand(0,tau);
    const root=add(center,polar(angle,spread*size*.42,0));
    const height=size*(rand(.44,.81)-.24*spread);
    reef.grid(7,12,(arc,level)=>{
      const mid=add(root,polar(angle,size*spread*level*.31,height*level));
      mid[0]+=size*.066*(sin(level*6+offset)-sin(offset));
      const radius=size*(level===1?.0001:.026+.014*exp(-((level-.89)**2)*192));
      return [add(mid,polar(arc*tau,radius,0)),polar(arc*tau,1,level>.8?.8:0),level>.74?color:hue,[2,.32+level*.8,level*level*size*.12]];
    });
  }
}
function sponge(base,size,hue){
  for(let idx=0;idx<10;idx++){
    const theta=2.4*idx,root=add(base,polar(theta,.265*size*sqrt(idx/10),0));
    const radius=rand(.067,.144)*size,height=rand(.26,.85)*size;
    const profile=[[0,.72,.45],[.6,.96,.85],[.94,.89,1],[1,.95,1.4],[.99,.7,1.2],[.93,.67,.58],[.52,0,.1]];
    reef.grid(15,6,(arc,dist)=>{
      const [level,width,light]=profile[Math.round(dist*6)],angle=tau*arc;
      const middle=add(root,polar(theta,height*level*.252,height*level));
      const pos=add(middle,polar(angle,radius*width,radius*.1*sin(angle*4+idx)));
      return [pos,polar(angle,dist>.55?-1:1,dist===.5?2:.15),hue,[2,light,0]];
    });
  }
}
function meadow(center,size){
  for(let idx=0;idx<26;idx++){
    const theta=rand(0,tau),growth=rand(.41,1.24)*size,slant=rand(.14,.82);
    const root=add(center,polar(theta,size*rand(.012,.33),0));
    const tint=lerp([.044,.343,.251],[.572,.775,.277],rand());
    reef.grid(2,7,(across,level)=>{
      const arc=theta+level*.52;
      const blade=add(root,polar(theta,slant*growth*level*level,growth*level));
      const width=size*(.052*sin((level+.24)*2.53)+.003);
      const edge=polar(arc+PI/2,(across*2-1)*width,across===.5?width*.3:0);
      return [add(blade,edge),polar(arc+across-.5,1,.58),tint,[2,.22+level*.8,size*level*level*.176]];
    });
  }
}
function outcrop(left,depth,base,height,radius,kind,color,scale){
  const rock=[.183,.236,.259];
  stone([left,base+height*.36,depth],[radius,height*.64,radius*.85],rock,26);
  for(let idx=0;idx<10;idx++){
    const point=add([left,base,depth],polar(2.4*idx,rand(.4,1)*radius,rand(.04,.59)*height));
    const width=rand(.18,.5)*radius;
    stone(point,[width,width*rand(.6,1.3),width*.87],mul(rock,rand(.61,1.31)),14);
  }
  const top=[left,base+height*.9,depth];
  kind(top,scale,palette[color]);
  if(height>.9)plates([left-radius*.28,base+height*.48,depth+radius*.6],radius*.65,palette[(color+1)%6]);
  if(reef.vertices.length>550000)flushReef();
}
function fan(base,size,hue){staghorn(base,size,hue,true)}
const coast=(east,north)=>{
  const island=(across,along,width)=>exp(-((east-across)**2+(north-along)**2)/width);
  const ridge=15*island(9,50,510)+20*island(-61,64,705)+17*island(85,48,500);
  const shelf=5.3*island(-12,29,233)-6*island(-51,-6,585);
  const fissure=exp(-(((east-6*sin(north*.06))/9)**2));
  const cliff=clamp((-north-28)/64);
  const canyon=clamp((-north-9)/24)*fissure*(17+cliff*32);
  const shape=sin(east*.137+north*.119)+.54*sin(north*.31-east*.08)+.26*sin(east*.33+north*.41);
  return -.17+ridge+shelf-96*cliff*cliff*(3-2*cliff)-canyon+shape*(.14+clamp(hypot(east,north)/64)*1.37+cliff*4);
};
const dark=[.252,.262,.233];
function terrain(){
  for(let east=-240;east<240;east+=40)for(let north=-240;north<240;north+=40){
    const resolution=abs(east)<101&&abs(north)<130?44:12;
    reef.grid(resolution,resolution,(across,along)=>{
      const left=east+across*40,deep=north+along*40;
      const normal=norm([coast(left-.26,deep)-coast(left+.26,deep),.52,coast(left,deep-.26)-coast(left,deep+.26)]);
      return [[left,coast(left,deep),deep],normal,sandy,[0,1,0]];
    });
    flushReef();
  }
}
function kelp(root,height){
  let prev=root;
  for(let idx=1;idx<=15;idx++){
    const reach=idx/15,angle=idx*2.39+root[0];
    const joint=add(root,[.38*sin(reach*6)+reach*.67,reach*height,.18*cos(reach*5)]);
    const color=lerp([.074,.252,.144],[.59,.62,.124],rand(.1,.9));
    limb(prev,joint,.052,.05,color,color);
    const length=rand(.96,2.14);
    reef.grid(3,10,(across,along)=>{
      const turn=angle+.43*sin(along*4.1),width=(across-.5)*.44*sin(along*PI);
      const tip=add(joint,polar(turn,along*length*.57,along*length*.72+.12*sin(along*7)));
      const point=add(tip,polar(turn+PI/2,width,.17*cos(along*24)*width));
      return [point,polar(turn+across-.5,-1,.54),color,[3,.6+along*.56,along*.36]];
    });
    prev=joint;
  }
}
function palms(){
  for(const [east,north] of [[9,50],[-61,64],[85,48]])for(let tree=0;tree<19;tree++){
    const across=east+rand(-11,11),depth=north+rand(-11,11),height=coast(across,depth);
    if(height<sea+.2)continue;
    const trunk=[across,height-.36,depth],crown=add(trunk,[rand(-1,1),rand(4,8),rand(-1,1)]);
    barriers.push({center:lerp(trunk,crown,.29),radii:[.27,3.1,.27]});
    limb(trunk,crown,.26,.135,[.29,.19,.08],[.55,.44,.23],0,10);
    for(let idx=0;idx<14;idx++){
      const theta=idx*2.4,rise=rand(.24,2.4);
      reef.grid(2,38,(edge,reach)=>{
        const width=.52*sin(PI*reach)**.6*(.7+.3*cos(119*reach));
        const blade=add(crown,polar(theta,reach*3.34,sin(reach*PI)*1.24+reach*(rise-2.36)));
        return [add(blade,polar(theta+PI/2,(edge*2-1)*width,edge===.5?.15:0)),up,[.13,.46,.15],[3,.41+reach,.31*reach]];
      });
    }
  }
  flushReef();
}
function wreck(){
  const rust=[.47,.229,.124],pitch=[.143,.179,.163];
  for(const side of [-1,1]){
    for(let band=0;band<13;band++){
      if(side===-1&&band>=4&&band<=6)continue;
      reef.grid(6,9,(reach,level)=>{
        const bow=(band+reach)/13,shape=sin(PI*bow)**.61;
        const width=(.46+level**.58*3.06)*shape;
        return [[41+side*width+level*.59,-.7+level*(5.2+.62*cos(tau*bow))+side*shape*.49,-19+bow*24],
          [side,-.47+.26*level,0],rust,[4,.91,0]];
      });
    }
    for(let idx=0;idx<12;idx++){
      const depth=-18+idx*2,base=[41,.16,depth],top=[41.6+side*3.43*sin(PI*(idx+.5)/12)**.63,4+side*.37,depth];
      limb(base,top,.22,.126,pitch,rust);
      if(idx%2)staghorn(top,.72,palette[idx%6],false,true);
    }
  }
  for(const depth of [-12,-2]){
    limb([41,0,depth],[43,7.1,depth],.23,.14,pitch,rust);
    limb([39.2,5.6,depth],[45.9,5,depth],.12,.086,rust,rust);
  }
  for(let idx=0;idx<7;idx++){
    const depth=-13+idx*2;
    barriers.push({center:[41.3,1.8,depth],radii:[2.67,1.87,1.42]});
  }
  flushReef();
}
function growWorld(){
  terrain();palms();wreck();
  for(const side of [-1,1]){
    for(let idx=0;idx<8;idx++){
      const north=-idx*2.34+3.7,across=side*(3.6+rand(0,1.6));
      const height=rand(1.4,3.71),width=rand(1.16,2.14);
      const shape=[staghorn,plates,fan,sponge][(idx+(side===1?1:0))%4];
      outcrop(across,north,coast(across,north),height,width,shape,(idx*5+(side>0?2:1))%6,rand(1.12,1.96));
      for(let clump=0;clump<7;clump++){
        const root=[across-side*rand(.94,2),coast(across,north)+.03,north+rand(-1,1)];
        meadow(root,rand(.45,1.21));
        if(clump%3===0)staghorn(root,rand(.6,1),palette[clump%palette.length],false,true);
      }
      flushReef();
    }
    outcrop(side*2.81,4.96,-.16,.85,.96,anemone,side===1?2:4,.98);
    flushReef();
    for(let idx=0;idx<20;idx++){
      const north=-23-idx*1.47,across=side*5.5+6*sin(north*.06);
      const floor=coast(across,north);
      stone([across,floor+2.8,north],[3.6,8.73,2.6],dark,20,.19);
      if(idx>2&&idx<13&&side===1)stone([across-5.3,floor+8.1,north],[6.13,2.46,2.72],dark,22,.128);
      if(idx%3===0)fan([across-side*3.1,floor+1,north],1.77,palette[3]);
      flushReef();
    }
  }
  for(let idx=0;idx<118;idx++){
    const east=rand(-59,-29),north=rand(-25,13),height=coast(east,north);
    kelp([east,height-.17,north],rand(5.3,sea-height));
    meadow([east,height,north],rand(1.5,3));
    if(idx%9===8)flushReef();
  }
  for(let idx=0;idx<48;idx++){
    const east=rand(32,61),north=rand(-124,-87),height=coast(east,north);
    const rise=rand(2,10),rim=[east,height+rise,north];
    stone([east,height,north],[1.84,rise,1.95],[.156,.117,.133],18,.21);
    stone(rim,[.58,.07,.55],[1,.23,.036],16,.15,6);
    vents.push(rim);
    reef.grid(32,8,(arc,reach)=>{
      const angle=arc*tau,width=1.12-.63*reach+.056*sin(angle*7.);
      const edge=reach*(.14+.12*sin(angle*5.+east)+.1*cos(angle*9.));
      const point=add(rim,polar(angle,width,(reach-1.)*min(2.,rise*.64)+edge));
      return [point,polar(angle,1,.46),[.24,.166,.14],[1,1,0]];
    });
    if(idx%5===4)flushReef();
  }
  for(let patch=0;patch<260;patch++){
    const east=rand(-108,115),north=rand(-147,66),height=coast(east,north);
    if(abs(east)<7&&north>-30||height>7)continue;
    for(let idx=0;idx<6;idx++){
      const across=east+rand(-4,4),deep=north+rand(-4,4),floor=coast(across,deep);
      const radius=rand(.74,3.3),rise=radius*rand(.57,1.34);
      stone([across,floor,deep],[radius,rise,radius*.87],dark,14,.22);
      if(idx%2===0){
        const root=[across,floor+rise*.81,deep];
        staghorn(root,radius*.93,floor<-24?[.046,.949,.972]:palette[idx],false,true);
      }
    }
    flushReef();
  }
  for(let idx=0;idx<34;idx++){
    const east=rand(-48,-20),north=rand(-122,-102);
    staghorn([east,coast(east,north),north],rand(1.45,5.05),idx%2?[.066,.932,1.]:[.528,.223,1.],false,true);
    if(idx%7===0)flushReef();
  }
  for(const side of [-1,1])for(let idx=0;idx<16;idx++){
    const across=side*rand(1.76,3.71),depth=rand(-4,5.4),height=coast(across,depth);
    const size=rand(.46,1.22);
    stone([across,height+.16,depth],[size*.76,size*.55,size*.69],dark,18);
    const root=[across,height+.52*size,depth];
    if(idx%3===0)sponge(root,size,palette[idx%5]);
    else if(idx%3===1)plates(root,size,palette[idx%6]);
    else staghorn(root,size*1.1,palette[idx%6],false,true);
    if(idx%5===4)flushReef();
  }
  for(let idx=0;idx<420;idx++){
    const east=rand(-6.4,6.4),north=rand(-10,11),radius=rand(.02,.137);
    stone([east,coast(east,north),north],[radius,radius*.61,radius*.82],sandy,8,.16,2);
  }
  flushReef();indexBarriers();
}
const reefShader=program(attributes+camera+`
out vec3 world,normalOut,albedo,info;
void main(){
  world=pos;normalOut=normal;info=data;albedo=tint;
  vec2 delta=world.xz-eye.xz;
  float push=1.-smoothstep(.1,1.84,length(world-eye));
  world.xz+=data.z*(vec2(sin(clock*.96+pos.z+pos.y),.48*cos(clock+pos.x))+3.*push*delta);
  gl_Position=project(world);
}`,camera+lighting+`
uniform sampler2D sand,sandN,rock,rockN,gravel,gravelN,coral,coralN;
in vec3 world,normalOut,albedo,info;out vec4 frag;
void main(){
  vec3 normal=normalize(normalOut),view=normalize(eye-world),base=albedo;
  int material=int(info.x+.5);
  if(dot(normal,view)<0.)normal=-normal;
  vec2 uv=world.xz/3.6;
  float scale=rough(uv*.159);
  vec3 micro=vec3(0.);
  if(info.x<.5){
    float rub=smoothstep(.39,.69,scale+.19*(1.-normal.y));
    base=mix(texture(sand,uv).rgb*1.63,texture(gravel,uv*.81).rgb*1.25,rub);
    micro=mix(texture(sandN,uv).rgb,texture(gravelN,uv*.81).rgb,rub)*2.-1.;
    normal=normalize(normal+.71*vec3(micro.x,0.,-micro.y));
    base*=.974+.047*sin(world.z*15.+world.x*6.+rough(uv)*13.);
    base*=mix(vec3(1.),vec3(.27,.31,.3),smoothstep(8.,37.,8.65-world.y));
    if(world.y>9.5)base*=mix(vec3(1.),vec3(.33,.64,.23),smoothstep(9.5,11.,world.y));
  }else{
    vec3 axis=abs(normal);
    vec2 plane=(axis.y>max(axis.x,axis.z)?world.xz:axis.z>axis.x?world.xy:world.zy)*.64;
    if(material==1||material==4){
      base=texture(rock,plane*.54).rgb*(material==4?vec3(1.32,.66,.47):albedo*3.87);
      base+=vec3(.28,.107,.195)*smoothstep(.44,.65,scale)*texture(coral,plane*1.7).r;
      micro=texture(rockN,plane*.54).rgb*2.-1.;
    }else{
      float textureScale=material==3?1.3:2.11;
      base*=.47+texture(coral,plane*textureScale).rrr*.88;
      micro=texture(coralN,plane*textureScale).rgb*2.-1.;
      if(material==3)base*=.88+.12*sin(plane.y*121.);
    }
    normal=normalize(normal+.49*vec3(micro.xy,0.));
  }
  float light=max(0.,dot(normal,normalize(sun))),rim=pow(1.-max(0.,dot(normal,view)),2.);
  float rays=world.y<8.65?caustic(world)*daylight():0.;
  vec3 color=base*(vec3(.29,.405,.466)+normal.y*.118+light*(.66+1.2*rays)+rim*.121)*info.y;
  color=water(color,world);
  if(info.x>5.5)color+=vec3(1.,.265,.024)*exp(-length(eye-world)*.046)*(.82+.18*sin(clock*3.+world.x));
  if(abs(info.x-2.)<.4&&world.y<-22.)color+=base*exp(-length(eye-world)*.048)*(1.18+.37*sin(2.*clock+world.y));
  if(world.y<-61.)color+=vec3(1.,.14,.03)*smoothstep(27.,44.,world.x)*(.19+.1*scale)*exp(-length(world-eye)*.096);
  frag=vec4(color,1.);
}`);
