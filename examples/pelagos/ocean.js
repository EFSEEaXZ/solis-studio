'use strict';
const canvas=document.querySelector('canvas');
const gl=canvas.getContext('webgl2',{alpha:false,antialias:false});
if(!gl){document.body.innerText='Для аквариума нужен WebGL 2. Включите аппаратное ускорение в браузере.';throw Error('WebGL 2')}
const {sin,cos,PI,sqrt,abs,pow,min,max,exp,hypot}=Math, tau=2*PI;
const clamp=(val,low=0,high=1)=>min(high,max(low,val));
const mix=(start,end,ratio)=>start+(end-start)*ratio;
const add=(pos,vec)=>pos.map((val,idx)=>val+vec[idx]);
const sub=(pos,vec)=>pos.map((val,idx)=>val-vec[idx]);
const mul=(vec,factor)=>vec.map(val=>val*factor);
const norm=vec=>mul(vec,1/(hypot(...vec)||1));
const cross=([ax,ay,az],[bx,by,bz])=>[ay*bz-az*by,az*bx-ax*bz,ax*by-ay*bx];
const dot=(first,second)=>first.reduce((sum,val,idx)=>sum+val*second[idx],0);
const lerp=(first,second,ratio)=>first.map((val,idx)=>mix(val,second[idx],ratio));
const up=[0,1,0];
let seed=93882;
function rand(low=0,high=1){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return mix(low,high,seed/4294967296)}
function program(vertex,fragment){
  const handle=gl.createProgram();
  for(const [kind,source] of [[gl.VERTEX_SHADER,vertex],[gl.FRAGMENT_SHADER,fragment]]){
    const shader=gl.createShader(kind);
    gl.shaderSource(shader,'#version 300 es\nprecision highp float;\nprecision highp int;\n'+source);
    gl.compileShader(shader);
    if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(shader));
    gl.attachShader(handle,shader); gl.deleteShader(shader);
  }
  gl.linkProgram(handle);
  if(!gl.getProgramParameter(handle,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(handle));
  const loc={};
  for(let idx=0;idx<gl.getProgramParameter(handle,gl.ACTIVE_UNIFORMS);idx++){
    const name=gl.getActiveUniform(handle,idx).name;loc[name]=gl.getUniformLocation(handle,name);
  }
  return {use(){gl.useProgram(handle);return loc}};
}
class Mesh {
  vertices=[]; indices=[];
  grid(cols,rows,point){
    const start=this.vertices.length/12;
    for(let row=0;row<=rows;row++)for(let col=0;col<=cols;col++){
      const [pos,normal,tint,data]=point(col/cols,row/rows);
      this.vertices.push(...pos,...normal,...tint,...data);
      if(col&&row){
        const end=start+row*(cols+1)+col;
        this.indices.push(end-cols-2,end-cols-1,end,end-cols-2,end,end-1);
      }
    }
  }
  upload(){
    const vao=gl.createVertexArray(), count=this.indices.length;
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(this.vertices),gl.STATIC_DRAW);
    for(let attr=0;attr<4;attr++){
      gl.enableVertexAttribArray(attr); gl.vertexAttribPointer(attr,3,gl.FLOAT,false,48,12*attr);
    }
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,gl.createBuffer());
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,new Uint32Array(this.indices),gl.STATIC_DRAW);
    gl.bindVertexArray(null); this.vertices=[];this.indices=[];
    return ()=>{gl.bindVertexArray(vao);gl.drawElements(gl.TRIANGLES,count,gl.UNSIGNED_INT,0)};
  }
}
const attributes=`
layout(location=0) in vec3 pos;
layout(location=1) in vec3 normal;
layout(location=2) in vec3 tint;
layout(location=3) in vec3 data;`;
const camera=`
uniform mat3 basis;
uniform vec3 eye;
uniform vec2 lens;
uniform float clock;
vec4 project(vec3 world){
  vec3 view=(world-eye)*basis;
  return vec4(view.xy*lens,-view.z*1.000175-.085,-view.z);
}`;
let time=0,origin=[0,3.65,9],frame=[1,0,0,0,1,0,0,0,1],lens=[1,1];
let hour=10.4,storm=0,weather=0,lamp=false,quality=1;
const sea=8.65;
const waveHeight=(east,north)=>sea+(.12+storm*.65)*(sin(east*.72+north*.47+time*1.6)+.48*sin(north*1.62-time*2.13+east*.31));
const atlasNames=['sand','sand-normal','basalt','basalt-normal','gravel','gravel-normal','reef','reef-normal'];
const atlasUniforms=['sand','sandN','rock','rockN','gravel','gravelN','coral','coralN'];
const asset=name=>window.packedAssets?.[name]??`assets/${name}`;
const ready=Promise.all(atlasNames.map(async(name,idx)=>{
  const image=new Image();image.src=asset(`${name}.webp`);await image.decode();
  gl.activeTexture(gl.TEXTURE0+idx+1);gl.bindTexture(gl.TEXTURE_2D,gl.createTexture());
  gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,image);gl.generateMipmap(gl.TEXTURE_2D);
}));
function bindCamera(shader){
  const loc=shader.use();
  gl.uniformMatrix3fv(loc.basis,false,frame);gl.uniform3fv(loc.eye,origin);
  gl.uniform2fv(loc.lens,lens);gl.uniform1f(loc.clock,time);
  const arc=(hour-6)*PI/12;
  gl.uniform3f(loc.sun,-cos(arc)*.92,sin(arc),-.39);
  gl.uniform1f(loc.storm,storm);gl.uniform1f(loc.lightOn,lamp?1:0);gl.uniform1i(loc.map,0);
  gl.uniform1f(loc.surface,waveHeight(origin[0],origin[2]));
  if(loc.sand)atlasUniforms.forEach((key,idx)=>gl.uniform1i(loc[key],idx+1));
  if(loc.shadeMap){
    gl.uniform1i(loc.shadeMap,9);gl.uniform1f(loc.shadeAmount,shadowStrength);
    gl.uniformMatrix3fv(loc.shadeBasis,false,shadowBasis);gl.uniform3fv(loc.shadeOrigin,shadowOrigin);
  }
  return loc;
}
const textures=`
uniform sampler2D map;
uniform vec3 sun;
uniform float storm,lightOn,surface;
float noise2(vec2 coord){return texture(map,coord/512.).r;}
float rough(vec2 coord){return texture(map,coord).g;}
float daylight(){return smoothstep(-.18,.43,sun.y)*(1.-storm*.57);}
vec3 sunColor(){return mix(vec3(.12,.23,.42),mix(vec3(1.33,.64,.34),vec3(1.06,1.,.96),smoothstep(.04,.61,sun.y)),daylight());}
float depth(){return max(0.,8.65-eye.y);}
vec3 ocean(vec3 ray){
  float angle=max(0.,dot(ray,normalize(sun)));
  float above=smoothstep(-.57,.74,ray.y);
  vec3 blue=mix(vec3(.01,.095,.19),vec3(.008,.66,.765),above*above)+vec3(.34,.54,.43)*pow(angle,4.);
  blue=mix(blue,vec3(.034,.36,.284),smoothstep(22.,48.,-eye.x)*smoothstep(-30.,-12.,eye.y)*.67);
  return (.34+.76*daylight())*mix(blue*exp(-depth()*.025),vec3(.004,.042,.095)+max(ray.y,0.)*vec3(.008,.09,.104),smoothstep(21.,89.,depth()));
}
float beams(vec3 ray){
  float ang=(ray.x+sun.x*.52*ray.y+.19*ray.z)/max(.22,1.37-ray.y);
  float slow=clock*.051;
  float rays=.48*noise2(vec2(ang*16.,slow+12.))+.33*noise2(vec2(ang*45.+slow,slow+6.))+.19*noise2(vec2(ang*137.,slow));
  return pow(rays,2.37)*exp(-abs(ang+.36)*2.33)*smoothstep(-.72,.66,ray.y)*exp(-.038*depth())*daylight()*1.6;
}
vec3 skyColor(vec3 ray){
  float height=max(.001,ray.y),glare=max(0.,dot(ray,normalize(sun)));
  vec3 horizon=mix(vec3(1.16,.529,.24),vec3(.67,.869,.995),smoothstep(.0,.42,sun.y));
  vec3 sky=mix(horizon,vec3(.09,.39,.71),pow(height,.44));
  vec2 plane=ray.xz/(height+.08)*.116+clock*.002;
  float cover=.72*rough(plane)+.2*rough(plane*3.)+.08*rough(plane*10.);
  sky=mix(sky,mix(vec3(1.),vec3(.21,.28,.36),storm),smoothstep(.49,.63,cover+storm*.21));
  vec3 night=vec3(.017,.045,.116)+step(.988,noise2(ray.xz*1380.))*.77+smoothstep(.9992,.9997,dot(ray,-normalize(sun)));
  return mix(night,sky+vec3(1.,.84,.57)*(pow(glare,36.)*.53+pow(glare,2150.)*6.),smoothstep(-.23,.16,sun.y));
}`;
const shadowSpace=`
uniform mat3 shadeBasis;
uniform vec3 shadeOrigin;
vec3 sunSpace(vec3 point){return (point-shadeOrigin)*shadeBasis/vec3(25.,25.,56.);}`;
const lighting=textures+shadowSpace+`
uniform highp sampler2DShadow shadeMap;
uniform float shadeAmount;
float visibility(vec3 point){
  if(shadeAmount==0.)return 1.;
  vec3 uv=sunSpace(point)*.5+.5;
  float edge=max(abs(uv.x-.5),abs(uv.y-.5));
  if(edge>.5||abs(uv.z-.5)>.5)return 1.;
  uv.z-=.00052;
  vec2 tap=vec2(.00059,.00027);
  float direct=.25*(texture(shadeMap,uv+vec3(tap,0.))+texture(shadeMap,uv-vec3(tap,0.))
    +texture(shadeMap,uv+vec3(-tap.y,tap.x,0.))+texture(shadeMap,uv+vec3(tap.y,-tap.x,0.)));
  return mix(1.,direct,shadeAmount*(1.-smoothstep(.36,.5,edge)));
}
float caustic(vec3 world){
  vec2 coord=(world.xz+world.y*vec2(.47,-.54))*.115;
  vec2 shift=vec2(clock*.012,clock*.009);
  vec2 wave=vec2(rough(coord*.55+shift),rough(coord.yx*.8-shift))-.5;
  float first=texture(map,coord+.13*wave+shift*.35).b;
  float second=texture(map,coord.yx-.12*wave-shift*.23).b;
  return (first*first+second*second)*(.25+rough(coord*.7-shift));
}
vec3 water(vec3 color,vec3 world){
  float dist=length(world-eye);
  vec3 ray=(world-eye)/dist;
  float path=max(0.,dist-2.2);
  float submerged=step(eye.y,surface);
  vec3 torch=vec3(1.,.973,.835)*lightOn*pow(max(0.,dot(ray,-basis[2])),12.)*3./(1.+dist*dist*.047);
  vec3 transmittance=exp(-path*vec3(.083,.039,.033)-.0011*path*path);
  vec3 shade=exp(-depth()*vec3(.066,.024,.018));
  vec3 ambient=vec3(.142,.204,.278)+shade*1.046;
  vec3 incident=sunColor()*mix(.46,1.,visibility(world));
  vec3 wet=mix(ocean(ray),color*(incident*ambient+torch),transmittance);
  wet+=vec3(.49,.84,.87)*beams(ray)*min(dist*.06,1.1);
  vec3 dry=mix(color*(incident+torch),vec3(.58,.77,.88)*sunColor(),1.-exp(-.0038*dist));
  return mix(dry,wet,submerged);
}`;
function noiseAtlas(){
  const pixels=new Uint8Array(512*512*4);
  const points=Array.from({length:256},()=>[rand(.05,.95),rand(.05,.95)]);
  for(let row=0;row<512;row++)for(let col=0;col<512;col++){
    const index=(row*512+col)*4;
    pixels[index]=rand(0,256);
    let first=4,second=4;
    const cellX=col>>5,cellY=row>>5;
    for(let offsetY=cellY-1;offsetY<=cellY+1;offsetY++)for(let offsetX=cellX-1;offsetX<=cellX+1;offsetX++){
      const point=points[(offsetX&15)+16*(offsetY&15)];
      const distance=(col/32-point[0]-offsetX)**2+(row/32-point[1]-offsetY)**2;
      if(distance<first){second=first;first=distance}else second=min(second,distance);
    }
    pixels[index+2]=255/(1+33*(sqrt(second)-sqrt(first)));
  }
  function layer(across,down,step){
    const left=across-across%step,top=down-down%step;
    const right=(left+step)%512,bottom=(top+step)%512;
    const ease=val=>val*val*(3-2*val),fx=ease((across-left)/step),fy=ease((down-top)/step);
    const get=(col,row)=>pixels[4*(col+row*512)];
    return mix(mix(get(left,top),get(right,top),fx),mix(get(left,bottom),get(right,bottom),fx),fy);
  }
  for(let row=0;row<512;row++)for(let col=0;col<512;col++){
    pixels[(row*512+col)*4+1]=.48*layer(col,row,64)+.25*layer(col,row,32)+.15*layer(col,row,16)+.08*layer(col,row,8)+.04*layer(col,row,4);
  }
  gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,gl.createTexture());
  gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,512,512,0,gl.RGBA,gl.UNSIGNED_BYTE,pixels);gl.generateMipmap(gl.TEXTURE_2D);
}
noiseAtlas();
const quad=`out vec2 screen;
void main(){screen=vec2(gl_VertexID==1?3.:-1.,gl_VertexID==2?3.:-1.);gl_Position=vec4(screen,.99999,1.);}`;
const sky=program(quad,camera+textures+`
in vec2 screen;out vec4 frag;
void main(){
  vec3 ray=normalize(basis*vec3(screen/lens,-1.));
  vec3 light=eye.y>surface?skyColor(ray):ocean(ray)+vec3(.44,.89,1.)*beams(ray);
  frag=vec4(light+(noise2(gl_FragCoord.xy)-.5)*.011,1.);
}`);
const sheet=new Mesh();
sheet.grid(160,160,(across,along)=>{
  const stretch=axis=>axis*(22+367*axis**4);
  return [[stretch(across*2-1),sea,stretch(along*2-1)],up,up,up];
});
const waves=sheet.upload();
const waveShader=program(attributes+camera+textures+`
out vec3 world;
void main(){
  world=pos+vec3(eye.x,0,eye.z);
  world.y+=(.12+storm*.65)*(sin(world.x*.72+world.z*.47+clock*1.6)+.48*sin(world.z*1.62-clock*2.13+world.x*.31));
  gl_Position=project(world);
}`,camera+textures+`
in vec3 world;out vec4 frag;
void main(){
  vec3 ray=normalize(world-eye);
  vec2 plane=world.xz*.085,move=clock*vec2(.013,.027);
  vec2 warp=vec2(rough(plane+move),rough(plane.yx-move))-.5;
  float foam=texture(map,plane*.79+warp*.43+move*.21).b;
  float detail=rough(plane*2.7+warp+move)-.5;
  vec3 normal=normalize(vec3(warp.x+.29*detail,1.,warp.y+.24*detail)*vec3(1.24+storm,1.,1.24+storm));
  vec3 reflected=reflect(ray,normal);
  float fresnel=pow(1.-abs(dot(ray,normal)),4.);
  vec3 color;
  if(eye.y<surface){
    float window=smoothstep(.43,.88,dot(ray,normal));
    float glow=exp(-length(ray.xz-sun.xz*.76)*2.6);
    color=mix(ocean(ray)*(.72+warp.y*1.1),skyColor(ray)*vec3(.54,1.,1.),window);
    color+=sunColor()*(glow*(.65+detail)+foam*.45+detail*.32)*vec3(.49,.91,1.);
    color=mix(ocean(ray),color,exp(-.022*length(world-eye)));
    color+=vec3(.51,.87,.89)*beams(ray);
  }else{
    color=mix(vec3(.014,.272,.36)*sunColor(),skyColor(reflected),.13+.82*fresnel);
    color+=pow(max(0.,dot(reflected,normalize(sun))),280.)*sunColor()*2.1;
    color+=smoothstep(.18,.36,warp.y+detail*.4)*(.28+.5*storm)*daylight();
  }
  frag=vec4(color,eye.y>surface?.72+.28*fresnel:1.);
}`);
