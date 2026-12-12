'use strict';
const scatter=program(camera+`
uniform float height,substrate,storm,surface;
out float style,fade;
float hash(float index){return fract(sin(index*7.713+4.587)*3841.293);}
void main(){
  float index=float(gl_VertexID);
  vec3 start=vec3(hash(index*3.),hash(index*3.+1.),hash(index*3.+2.));
  float radius=.005+start.z*.016;
  vec3 world;
  if(eye.y>surface){
    world=eye+mod(22.*start+clock*vec3(1.8,-18.,0.),22.)-11.;
    fade=storm*.65;style=3.;radius=.111;
  }else if(index<320.){
    world=eye+vec3((start.x-.5)*3.8,start.y*1.14-.74,(start.z-.5)*3.8);
    style=2.;fade=(1.-start.y)*substrate*.13;radius=.21;
  }else{
    world=mod(20.*start+vec3(.092*clock,.082*clock,0.)-eye,20.)+eye-10.;
    world.y+=.16*sin(clock+world.x);
    style=1.;fade=.52*(1.-smoothstep(5.,10.,length(eye-world)));
    if(index<480.){
      style=0.;world=vec3(sin(index*17.)*4.19,mod(start.y*8.6+.56*clock,8.6),start.z*12.-8.);
      radius=.025+.072*start.z;fade=.63;
    }
  }
  gl_Position=project(world);
  gl_PointSize=clamp(height*radius/gl_Position.w,1.3,style==2.?110.:26.);
}`,`in float style,fade;out vec4 frag;
void main(){
  vec2 point=gl_PointCoord*2.-1.;float radius=length(point);
  vec3 hue=vec3(.68,.92,.98);
  float alpha=1.-smoothstep(.02,1.,radius);
  if(style==0.)alpha=(pow(radius,3.)+.93-smoothstep(.051,.45,length(point+.39)))*(1.-smoothstep(.81,1.,radius));
  if(style==2.)hue=vec3(.82,.75,.59);
  if(style==3.)alpha*=1.-smoothstep(.03,.16,abs(point.x+.16*point.y));
  frag=vec4(hue,alpha*fade);
}`);
const plume=program(camera+`
uniform vec3 vent;
uniform float height;
out float life,alpha;
void main(){
  float id=float(gl_VertexID),seed=fract(sin(id*32.2+vent.x)*8231.71);
  life=fract(clock*(.106+.048*seed)+id*.618);
  float spin=id*7.8+clock*.86,spread=(.21+life*1.56)*sqrt(seed);
  vec3 world=vent+vec3(sin(spin)*spread+life*life*1.9,life*6.,cos(spin)*spread);
  gl_Position=project(world);
  gl_PointSize=clamp(height*(.31+life*1.41)/gl_Position.w,1.,168.);
  alpha=(1.-life)*(1.-smoothstep(12.,34.,length(world-eye)));
}`,`in float life,alpha;out vec4 frag;
void main(){
  float radius=length(gl_PointCoord*2.-1.);
  vec3 smoke=mix(vec3(1.,.39,.097),vec3(.14,.21,.25),smoothstep(.0,.26,life));
  frag=vec4(smoke,.32*alpha*(1.-smoothstep(.0,1.,radius)));
}`);
const drops=program(quad,camera+textures+`
uniform float wet;
in vec2 screen;out vec4 frag;
void main(){
  vec2 coord=screen*vec2(lens.y/lens.x,1.)*8.;
  coord.y+=clock*.27;
  float seed=noise2(floor(coord)+.5);
  vec2 point=fract(coord)-.5+.27*vec2(cos(seed*51.),sin(seed*27.));
  float radius=length(point)/(.026+.19*seed);
  float alpha=pow(radius,3.)*(1.-smoothstep(.79,1.,radius))*(.18+seed*.52);
  frag=vec4(vec3(.52+point.y*2.5,.86,.94),wet*alpha);
}`);
const gloveShader=program(attributes+`
uniform float clock,stroke,side,ratio;
out vec3 tintOut,normalOut,point;
void main(){
  float cycle=clock*3.1+side*1.57;
  vec3 glove=pos;
  glove.x+=.417-.036*cos(cycle)+glove.y*.12;
  glove.y+=-.353-.24*(1.-stroke)+.069*sin(cycle);
  glove.z-=.67;
  glove.x*=side;
  float aspect=clamp(ratio,.5,1.98);
  gl_Position=vec4(glove.x*1.29*min(1.,1./aspect),glove.y*(1.1+.38*aspect),0.,-glove.z);
  normalOut=normal*vec3(side,1.,1.);tintOut=tint;point=pos;
}`,`in vec3 normalOut,tintOut,point;
out vec4 frag;
void main(){
  vec3 normal=normalize(normalOut);
  float fabric=.94+.06*cos(point.y*1550.)*sin(point.x*1450.);
  frag=vec4(tintOut*(.65+.34*normal.y)*fabric+vec3(.006,.076,.096)*pow(1.-abs(normal.z),2.),1.);
}`);
function gloveModel(){
  const glove=new Mesh(),rubber=[.031,.073,.104],cloth=[.064,.127,.153],seam=[.21,.78,.751];
  function piece(center,radii,tilt,hue){
    glove.grid(16,10,(arc,reach)=>{
      const dir=polar(arc*tau,sin(PI*reach),-cos(PI*reach));
      const pt=dir.map((val,idx)=>val*radii[idx]);pt[0]+=tilt*pt[1];pt[2]-=pt[1]*.51;
      return [add(center,pt),dir,hue,up];
    });
  }
  piece([.043,-.145,.074],[.075,.163,.056],-.45,rubber);
  piece([.002,-.057,.053],[.072,.031,.049],-.36,seam);
  piece([.001,-.042,.045],[.071,.029,.055],-.36,cloth);
  piece([-.034,.027,.004],[.068,.092,.043],-.36,rubber);
  for(let finger=0;finger<4;finger++){
    const offset=-.099+finger*.029,height=.123-.011*abs(1-finger);
    piece([offset,height,-.042],[.017,.068,.019],-.48+finger*.095,cloth);
    piece([offset-.018,height+.04,-.057],[.016,.024,.018],-.37,rubber);
  }
  piece([-.101,.045,-.012],[.023,.069,.022],-.99,cloth);
  return glove.upload();
}
const gloves=gloveModel();
function drawEffects(){
  gl.depthMask(false);const loc=bindCamera(scatter);
  gl.uniform1f(loc.height,canvas.height*lens[1]*.5);gl.uniform1f(loc.substrate,shifting);
  gl.drawArrays(gl.POINTS,0,quality?2830:1370);
  if(origin[1]<-42&&origin[0]>-4){
    const steam=bindCamera(plume);
    gl.uniform1f(steam.height,canvas.height*lens[1]*.5);
    for(const vent of vents)if(hypot(...sub(vent,origin))<34){
      gl.uniform3fv(steam.vent,vent);gl.drawArrays(gl.POINTS,0,quality?82:44);
    }
  }
  gl.depthMask(true);
  const stroke=clamp(hypot(...velocity)*.46-.09);
  if(stroke>.01&&!land&&!ui('hud').hidden){
    gl.disable(gl.DEPTH_TEST);const hand=gloveShader.use();
    gl.uniform1f(hand.clock,time);gl.uniform1f(hand.stroke,stroke);gl.uniform1f(hand.ratio,innerWidth/innerHeight);
    for(const side of [-1,1]){gl.uniform1f(hand.side,side);gloves()}
  }
  if(origin[1]>sea&&(foam>0||storm>.1)){
    gl.disable(gl.DEPTH_TEST);const wet=bindCamera(drops);gl.uniform1f(wet.wet,max(foam,storm));gl.drawArrays(gl.TRIANGLES,0,3);
  }
}
