import test from "node:test"; import assert from "node:assert";
import { newSession, addPoint, finishSample, toStorage, fromStorage, saveToStore, endsStroke, lostPenDown } from "./session.js";

test("ignores non-pen points", () => {
  const s = [];
  assert.equal(addPoint(s, { pointerType: "touch", x: 1, y: 1, timeStamp: 5, pressure: 0 }, 0), false);
  assert.equal(addPoint(s, { pointerType: "pen", x: 1, y: 2, timeStamp: 5, pressure: 0.3 }, 0), true);
  assert.deepEqual(s, [{ x: 1, y: 2, t: 5, p: 0.3 }]);
});

test("empty sample is rejected", () => {
  assert.throws(() => finishSample(newSession(new Date(0), () => 0.5), {}, [], {w:1,h:1}, 80, []), /empty sample/);
});

test("autosave round trip", () => {
  const s = newSession(new Date(0), () => 0.5);
  assert.deepEqual(fromStorage(toStorage(s)), s);
  assert.equal(fromStorage(null), null);
});

test("points are rounded to keep storage small", () => {
  const s = [];
  addPoint(s, { pointerType: "pen", x: 1.23456, y: 2.98765, timeStamp: 10.777, pressure: 0.123456 }, 0);
  assert.deepEqual(s, [{ x: 1.2, y: 3, t: 11, p: 0.123 }]);
});

test("saveToStore reports a full storage", () => {
  const full = { setItem() { throw new Error("QuotaExceededError"); } };
  const ok = { data: {}, setItem(k, v) { this.data[k] = v; } };
  const s = newSession(new Date(0), () => 0.5);
  assert.equal(saveToStore(full, s), false);
  assert.equal(saveToStore(ok, s), true);
});

test("only the active pen pointer ends a stroke", () => {
  assert.equal(endsStroke(7, { pointerId: 9 }), false);
  assert.equal(endsStroke(7, { pointerId: 7 }), true);
});

test("a pen move with the tip down and no stroke means the pen-down was lost", () => {
  assert.equal(lostPenDown(null, { pointerType: "pen", buttons: 1 }), true);
  assert.equal(lostPenDown(null, { pointerType: "pen", buttons: 0 }), false); // Pencil hover
  assert.equal(lostPenDown(null, { pointerType: "touch", buttons: 1 }), false); // palm
  assert.equal(lostPenDown([], { pointerType: "pen", buttons: 1 }), false); // stroke already open
  assert.equal(lostPenDown(null, { pointerType: "mouse", buttons: 1 }, true), true);
});
