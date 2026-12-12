const fishShader=program(attributes+camera+`
uniform mat3 pose;
uniform vec3 center;
uniform float size,phase,bend;
out vec3 world,local,normals,uv,detail;
void main(){
  local=pos;uv=tint;detail=data;
  vec3 bent=pos;
  float trail=max(pos.x-.21,0.);
  float wave=phase-trail*5.6;
  bent.z+=trail*trail*(.183*sin(wave)+bend)+.012*sin(phase+1.2);
  bent.x-=trail*trail*.02*abs(cos(wave));
  if(data.x==4.){
    float beat=sin(phase*1.39+2.*tint.y);
    bent.z+=data.y*tint.y*.057*beat;
    bent.y+=tint.y*.018*cos(phase*1.39);
  }
  if(data.x==1.||data.x==2.||data.x==5.)bent.z+=.013*tint.y*sin(phase*1.6-10.*pos.x);
  bent.x-=.45;
  world=center+size*pose*bent;
  vec3 surface=normal;
  surface.x-=normal.z*trail*(.36*sin(wave)-trail*cos(wave)+2.*bend);
  normals=pose*surface;
  gl_Position=project(world);
}`,camera+lighting+`
uniform int species;
in vec3 world,local,normals,uv,detail;
out vec4 frag;
float within(float dist,float width){float aa=max(.001,fwidth(dist)*.57);return 1.-smoothstep(width-aa,width+aa,abs(dist));}
vec3 ink=vec3(.025,.033,.071), cream=vec3(1.,.975,.87);
vec3 paint(vec2 coord){
  float along=coord.x,high=coord.y;
  if(species==0){
    vec3 orange=mix(vec3(.97,.22,.012),vec3(1.,.56,.036),smoothstep(-.08,.13,high));
    float stripe=min(abs(along-.243-.24*high+1.15*high*high)-.042,
      min(abs(along-.51+.065*exp(-pow(abs(high-.014)*17.,2.))-.14*high)-.052,
      abs(along-.736-.11*high)-.028));
    stripe+=.002*sin(high*73.+along*32.);
    float aa=max(fwidth(stripe)*.6,.001);
    return mix(cream,mix(ink,orange,smoothstep(.009-aa,.009+aa,stripe)),smoothstep(-aa,aa,stripe));
  }
  if(species==1){
    vec3 blue=mix(vec3(.35,.71,1.),vec3(.055,.285,1.),smoothstep(-.19,.09,high));
    float band=along-.16;
    float base=.10-.255*band+.19*pow(abs(band),2.);
    float width=.016+.101*smoothstep(.01,.29,band)-.076*smoothstep(.42,.65,band);
    float oval=length(vec2((along-.428)*8.4,(high-.063+.075*(along-.43))*24.));
    float mark=within(high-base,width)*smoothstep(.13,.19,along)*smoothstep(.95,1.06,oval);
    blue=mix(blue,vec3(.018,.035,.115),mark);
    return mix(blue,vec3(1.,.87,.06),smoothstep(.694,.708,along-abs(high)*1.94));
  }
  if(species==2){
    vec3 yellow=mix(vec3(1.,.62,.015),vec3(1.,.92,.04),smoothstep(-.15,.17,high));
    yellow+=.09*exp(-abs(high-.018)*140.)*smoothstep(.13,.45,along);
    return mix(yellow,cream,within(high,.008)*within(along-.721,.041));
  }
  if(species==3){
    float grid=along+abs(high+.06-(along-.42)*.79)*.86;
    vec3 scale=mix(cream,vec3(.14,.15,.19),within(fract(grid*12.)-.5,.075)*smoothstep(.2,.33,along));
    scale=mix(scale,vec3(1.,.76,.01),smoothstep(.58,.63,along+high*.71));
    return mix(scale,ink,within(along-.181-high*.35,.046));
  }
  if(species==6)return mix(vec3(.93,.92,.67),ink,within(fract(along*6.5+high*.33)-.5,.138)) + vec3(.129,.04,0.)*smoothstep(.0,.085,high);
  if(species==7)return mix(vec3(.072,.54,.47),vec3(.12,.9,.91),within(fract(high*38.+sin(along*13.)*.47)-.5,.19));
  if(species==8)return mix(vec3(.69,.35,.069),vec3(.95,.93,.73),within(fract(along*11.+high*4.3)-.5,.23));
  if(species==4)return mix(vec3(.79,.985,1.),vec3(.018,.77,.69),smoothstep(-.14,.13,high));
  return mix(vec3(1.,.51,.24),vec3(1.,.19,.04),smoothstep(-.16,.08,high));
}
void main(){
  vec3 facing=normalize(eye-world),normal=normalize(normals);
  if(dot(normal,facing)<0.)normal=-normal;
  float rim=1.-max(0.,dot(normal,facing));
  int part=int(detail.x+.5);
  vec3 color=paint(local.xy);
  float shine=.12,alpha=1.;
  if(part==0){
    float lip=local.y-detail.y+.007*sin(min(1.,local.x*13.)*3.8);
    float edge=local.x-.279+.094*pow(abs((local.y-.008)*6.4),2.);
    float gill=within(edge,.0035)*smoothstep(-.13,-.056,local.y)*(1.-smoothstep(.016,.088,local.y));
    color*=1.-gill*.47;
    color=mix(color,ink,.83*within(lip,.004)*(1.-smoothstep(.044,.084,local.x)));
    color*=1.-.65*within(length(local.xy-vec2(.078,detail.y+.036)),.004);
    float row=local.y*65.;
    vec2 tile=vec2(local.x*60.+floor(row)*.5,row);
    float scales=length(fract(tile)-.5);
    float resolve=1.-smoothstep(.3,1.1,fwidth(row));
    color*=1.+resolve*smoothstep(.12,.33,local.x)*(.068*cos(scales*7.)+.024*sin(dot(floor(tile),vec2(33.,23.))));
    color+=.065*exp(-abs(local.y-.057+.05*local.x)*110.)*smoothstep(.22,.5,local.x);
  }else if(part==6){
    float radius=length(uv.xy);
    vec3 iris=species==0?vec3(.98,.38,.026):species==1?vec3(.12,.23,.43):vec3(.98,.79,.25);
    color=mix(vec3(.008,.012,.023),iris*(.8-.22*uv.y+.09*cos(atan(uv.y,uv.x)*51.)),smoothstep(.52,.62,radius)*(1.-smoothstep(.78,.94,radius)));
    color+=vec3(.82,.96,1.)*(1.-smoothstep(.065,.17,length(uv.xy-vec2(-.21,.27))));
    shine=.62;
  }else{
    float edge=uv.y;
    if(part==3||part==4||part==5)edge=max(edge,abs(uv.x*2.-1.));
    float rays=cos((uv.x*(part==1?34.:15.)+.13*uv.y)*6.283);
    if(species==0){
      if(part>2)color=vec3(1.,.345,.017);
      color=mix(color,ink,smoothstep(.735,.8,edge));
      color=mix(color,cream,.81*smoothstep(.93,.995,edge));
    }else if(species==1){
      color=vec3(.085,.22,.83);
      if(part==3||part==4)color=mix(vec3(.035,.055,.13),vec3(1.,.87,.025),part==3?1.-smoothstep(.68,.84,abs(uv.x*2.-1.)):smoothstep(.6,.72,uv.y));
      else color=mix(color,ink,smoothstep(.78,.91,edge));
    }else if(species==3){
      color=mix(cream,vec3(1.,.74,.014),smoothstep(.37,.53,local.x));
      color=mix(color,ink,within(length(local.xy-vec2(.596,.219)),.038));
    }
    color*=.94+.072*rays;
    alpha=species>=4?.58:part==4?.85:.966;
    if(species==2)alpha=part==4?.48:.95;
    shine=.06;
  }
  float diffuse=max(dot(normal,sun),0.);
  vec3 halfRay=normalize(sun+facing);
  vec3 light=vec3(.76,.73,.73)+.34*diffuse+.13*normal.y;
  vec3 lit=color*light+pow(max(dot(halfRay,normal),0.),38.)*shine*vec3(.83,.96,1.);
  lit+=vec3(.22,.48,.64)*pow(rim,3.)*(.61+.38*normal.y);
  vec2 scaleUV=local.xy*vec2(67.,71.);
  float edge=length(fract(scaleUV+vec2(.49*floor(scaleUV.y),0.))-.5);
  float detailLevel=1.-smoothstep(.33,1.24,fwidth(scaleUV.x));
  if(part==0){
    lit*=.975+.075*noise2(local.xy*263.)+.048*(rough(local.xy*4.)-.5);
    lit+=vec3(.19,.22,.17)*within(edge-.405,.042)*detailLevel*max(.0,normal.y)*smoothstep(.18,.36,local.x);
    lit+=pow(max(0.,dot(halfRay,normal)),5.)*vec3(.1,.139,.146)*smoothstep(.27,.44,local.x);
  }
  lit+=caustic(world)*(.12+diffuse*.17)*color;
  frag=vec4(water(lit,world),alpha);
}`);
const outlines=[
  [[0,.009,.009,.01],[.045,.091,-.073,.051],[.16,.171,-.148,.091],[.313,.19,-.162,.104],[.5,.15,-.134,.077],[.68,.078,-.066,.037],[.78,.052,-.05,.018]],
  [[0,-.063,-.073,.011],[.075,.047,-.134,.045],[.19,.147,-.183,.082],[.35,.194,-.177,.093],[.51,.178,-.136,.071],[.696,.084,-.067,.032],[.81,.047,-.038,.015]],
  [[0,-.104,-.128,.012],[.07,-.044,-.134,.03],[.145,.102,-.174,.05],[.28,.215,-.229,.081],[.43,.225,-.213,.073],[.61,.142,-.142,.048],[.789,.043,-.039,.012]],
  [[0,-.087,-.107,.014],[.07,-.032,-.126,.023],[.165,.103,-.16,.047],[.32,.232,-.225,.074],[.485,.219,-.208,.071],[.64,.127,-.114,.042],[.793,.043,-.047,.015]],
  [[0,.027,.008,.01],[.112,.1,-.087,.05],[.295,.154,-.14,.07],[.5,.124,-.11,.052],[.72,.039,-.036,.02],[.786,.031,-.029,.012]]
];
function curve(keys,value){
  const index=clamp(keys.findIndex(row=>row[0]>=value)-1,0,keys.length-2);
  const left=keys[index],right=keys[index+1],prev=keys[max(0,index-1)],next=keys[min(index+2,keys.length-1)];
  const span=right[0]-left[0],ratio=clamp((value-left[0])/span);
  return left.map((val,idx)=>mix(val,right[idx],ratio*ratio*(3-2*ratio))+span*ratio*(1-ratio)*(
    (right[idx]-prev[idx])/(right[0]-prev[0])*(1-ratio)-(next[idx]-val)/(next[0]-left[0])*ratio));
}
function fishModel(species){
  const mesh=new Mesh(),keys=outlines[min(species,4)],length=keys.at(-1)[0];
  const mouth=(keys[0][1]+keys[0][2])*.5,small=species>=4;
  function body(along,angle){
    const [,top,bottom,depth]=curve(keys,clamp(along,0,length));
    const round=sqrt(max(.001,1-pow(max(0,1-along/.029),2)));
    return [along,(top+bottom)*.5+(top-bottom)*.5*sin(angle)*round,depth*cos(angle)*round];
  }
  mesh.grid(small?26:72,small?14:40,(along,arc)=>{
    const dist=along*length,angle=arc*tau;
    const tangent=sub(body(dist+.003,angle),body(dist-.003,angle));
    return [body(dist,angle),norm(cross(tangent,sub(body(dist,angle+.02),body(dist,angle-.02)))),[0,0,0],[0,mouth,0]];
  });
  const [socket,height,radius]=[[.126,.056,.033],[.128,.039,.026],[.173,.049,.032],[.194,.046,.028],[.128,.019,.038]][min(species,4)];
  const [,top,bottom,width]=curve(keys,socket);
  const depth=width*sqrt(1-pow((2*height-top-bottom)/(top-bottom),2));
  for(const side of [-1,1]){
    mesh.grid(small?10:24,small?5:12,(arc,tilt)=>{
      const radial=cos(tilt*PI*.5),point=[cos(arc*tau)*radial,sin(arc*tau)*radial,sin(tilt*PI*.5)*side];
      const offset=[point[0]*radius,point[1]*radius,point[2]*radius*.58+side*(point[0]-.16)*.007];
      return [add([socket,height,side*depth],offset),point,point,[6,side,0]];
    });
  }
  function fin(part,side,shape,steps=32){
    mesh.grid(small?10:steps,small?3:9,(ray,reach)=>{
      const tangent=sub(shape(ray+.002,reach),shape(ray-.002,reach));
      const axis=sub(shape(ray,reach+.002),shape(ray,reach-.002));
      return [shape(ray,reach),norm(cross(tangent,axis)),[ray,reach,0],[part,side,0]];
    });
  }
  for(const sign of [1,-1]){
    const dorsal=sign===1;
    const start=dorsal?(species===2?.195:.22):.415,end=species===2?.769:.733;
    fin(dorsal?1:2,0,(ray,reach)=>{
      const base=mix(start,end,ray),border=curve(keys,base)[dorsal?1:2];
      const crown=pow(max(0,sin(ray*PI)),.52);
      let rise=(species===2?.116:species===3?.081:small?.043:.055)*crown;
      if(species===0&&dorsal)rise*=1.15-.58*exp(-pow((ray-.545)*9,2));
      if(species===3&&dorsal)rise+=.02*ray;
      const length=reach*(rise+.014+.003*cos(160*ray));
      return [base+reach*crown*(species===2?.092:.06),border+sign*(length-.014),.003*reach*sin(142*ray)];
    },54);
    fin(5,sign,(ray,reach)=>[.27+.069*ray+reach*(.076-.041*ray),-.091-reach*(.128-.059*ray)*(small?.74:1),sign*(.026+.04*reach)]);
    fin(4,sign,(ray,reach)=>{
      const span=.187-.047*pow(2*ray-1,2);
      return [.257+.022*ray+reach*span,-.016+.052*ray+reach*(.095*ray-.114),sign*(keys[3][3]*.91+reach*.102)];
    });
  }
  fin(3,0,(ray,reach)=>{
    const level=2*ray-1;
    const notch=species===0?-.064:small?.123:species===1?.035:.017;
    const end=1-max(0,notch)+notch*level*level;
    const spread=species===0?.122:small?.112:.098;
    return [mix(length-.035,end,reach),level*mix(keys.at(-1)[1],spread,reach),.003*sin(95*ray)*reach];
  });
  if(species===3)fin(1,0,(ray,reach)=>[.536+reach*.39,.243+.118*reach+.012*ray*(1-reach)+.028*sin(PI*reach),0]);
  return mesh.upload();
}
const models=Array.from({length:9},(_,idx)=>fishModel(idx));
function drawFish(loc,kind,center,size,pose,phase,bend){
  gl.uniform3fv(loc.center,center);gl.uniform1f(loc.size,size);
  gl.uniformMatrix3fv(loc.pose,false,pose);gl.uniform1i(loc.species,kind);
  gl.uniform1f(loc.phase,phase);gl.uniform1f(loc.bend,bend);models[kind]();
}
