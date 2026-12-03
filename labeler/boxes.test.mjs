import test from "node:test"; import assert from "node:assert";
import { hit, merge, split, remove, add, setStrike, nextOnLine, nextInReading, readingOrder } from "./boxes.js";

const A = { x: 0, y: 0, w: 10, h: 10, strike: null };
const B = { x: 20, y: 2, w: 10, h: 10, strike: "single" };
const C = { x: 0, y: 50, w: 10, h: 10, strike: null };

test("merge covers both boxes", () => {
  const out = merge([A, B, C], 0, 1);
  assert.deepEqual(out, [{ x: 0, y: 0, w: 30, h: 12, strike: null }, C]);
});

test("split at x gives two boxes", () => {
  assert.deepEqual(split([A], 0, 4), [{ x: 0, y: 0, w: 4, h: 10, strike: null }, { x: 4, y: 0, w: 6, h: 10, strike: null }]);
  assert.deepEqual(split([A], 0, 0), [A]); // not inside the box
});

test("setStrike rejects unknown kind", () => {
  assert.equal(setStrike([A], 0, "double")[0].strike, "double");
  assert.throws(() => setStrike([A], 0, "wavy"));
});

test("hit finds the box under the point", () => {
  assert.equal(hit([A, B], 25, 5), 1);
  assert.equal(hit([A, B], 15, 5), -1);
});

test("add makes a positive box and remove takes it out", () => {
  const out = add([A], { x: 30, y: 30, w: -10, h: -5 });
  assert.deepEqual(out[1], { x: 20, y: 25, w: 10, h: 5, strike: null });
  assert.deepEqual(remove(out, 0), [out[1]]);
});

test("nextOnLine finds the nearest box to the right on the same line", () => {
  assert.equal(nextOnLine([B, A, C], 1), 0);
  assert.equal(nextOnLine([A, B, C], 1), -1);
});

test("merge joins the texts and split gives the first word to the left box", () => {
  const a = { ...A, text: "राम" }, b = { ...B, text: "के" };
  assert.equal(merge([a, b], 0, 1)[0].text, "राम के");
  const [l, r] = split([{ ...A, text: "राम के पास" }], 0, 4);
  assert.equal(l.text, "राम"); assert.equal(r.text, "के पास");
  assert.equal(split([{ ...A, text: "राम" }], 0, 4)[1].text, "");
});

test("nextInReading goes right, then to the start of the next line", () => {
  assert.equal(nextInReading([A, B, C], 0), 1);
  assert.equal(nextInReading([A, B, C], 1), 2);
  assert.equal(nextInReading([A, B, C], 2), -1);
});

test("readingOrder sorts by ruled line, then left to right", () => {
  const w = [{ x: 50, y: 40, w: 10, h: 18 }, { x: 5, y: 42, w: 10, h: 16 }, { x: 0, y: 2, w: 10, h: 17 }];
  assert.deepEqual(readingOrder(w, [20, 60]), [2, 1, 0]);
});
