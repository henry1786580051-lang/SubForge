export type WindowColors = {
  accent?:string; canvas?:string; dark?:boolean; inactive?:boolean;
  increase_contrast?:boolean; reduce_transparency?:boolean; reduce_motion?:boolean;
};
const valid = (s?: string): s is string => !!s && /^#[\da-f]{6}$/i.test(s);
const channels = (s:string) => [1,3,5].map(i => parseInt(s.slice(i,i+2),16));
function luminance(hex:string) {
  const [r,g,b] = channels(hex).map(c => c<=10 ? c/3294.6 : ((c/255+.055)/1.055)**2.4);
  return .2126*r+.7152*g+.0722*b;
}
export function contrast(a:string,b:string) {
  const x = luminance(a)+.05, y = luminance(b)+.05;
  return Math.max(x,y) / Math.min(x,y);
}
// Change only as much of the user's accent as the foreground/background pair needs.
function legible(hex:string, background:string, light:boolean, min:number) {
  const rgb = channels(hex);
  for (let i=0;i<=100;i++) {
    const candidate = "#" + rgb.map(n => Math.round(n+((light?255:0)-n)*i/100).toString(16).padStart(2,"0")).join("");
    if (contrast(candidate,background) >= min) return candidate;
  }
  return light ? "#ffffff" : "#000000";
}
export function colorRoles(caps:WindowColors,dark:boolean) {
  const hue = valid(caps.accent) ? caps.accent : (dark ? "#2997ff" : "#007aff");
  const ink = dark ? "#101114" : "#ffffff";
  return {
    "--canvas": caps.dark===dark && valid(caps.canvas) ? caps.canvas : (dark?"#232326":"#f5f5f7"),
    "--system-accent":hue,
    "--accent":legible(hue,dark?"#38393e":"#e9e9ec",dark,caps.increase_contrast?7:4.55),
    "--action":legible(hue,ink,dark,caps.increase_contrast?7:4.6),
    "--on-action":ink,
  };
}
export function observeAppearance() {
  const root = document.documentElement;
  let caps:WindowColors = {};
  const refresh = () => {
    const roles = colorRoles(caps,root.dataset.appearance==="dark");
    for (const [key,value] of Object.entries(roles)) root.style.setProperty(key,value);
  };
  const observer = new MutationObserver(refresh);
  observer.observe(root,{attributes:true,attributeFilter:["data-appearance"]});
  refresh();
  return {
    apply(value:WindowColors) {
      caps=value;
      root.dataset.inactive = String(!!caps.inactive);
      root.dataset.reduceTransparency = String(!!caps.reduce_transparency);
      root.dataset.reduceMotion = String(!!caps.reduce_motion);
      root.dataset.increaseContrast = String(!!caps.increase_contrast);
      refresh();
    },
    stop: () => observer.disconnect(),
  };
}
