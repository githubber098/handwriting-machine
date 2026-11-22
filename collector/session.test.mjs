import test from "node:test"; import assert from "node:assert";
import { newSession, addPoint, finishSample, toStorage, fromStorage } from "./session.js";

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
