import { expect, it } from "vitest";
import { colorRoles, contrast } from "./appearance";

for (const dark of [false,true]) {
  for (const increase_contrast of [false,true]) {
    it(`keeps controls and links legible in ${dark?"dark":"light"} mode with increase contrast ${increase_contrast}`,()=>{
      for (const accent of ["#000000","#ffffff","#ffcc00","#ff375f","#34c759","#007aff","#af52de","#8e8e93","#ff9500"]) {
        const roles = colorRoles({accent,increase_contrast},dark);
        const minimum=increase_contrast?7:4.5;
        expect(contrast(roles["--accent"],dark?"#38393e":"#e9e9ec")).toBeGreaterThanOrEqual(minimum);
        expect(contrast(roles["--action"],roles["--on-action"])).toBeGreaterThanOrEqual(minimum);
      }
    });
  }
}
it("ignores invalid values and stale canvas colors from the other appearance",()=>{
  const role = colorRoles({accent:"invalid",canvas:"#ffffff",dark:false},true);
  expect(role).toEqual(colorRoles({},true));
});
