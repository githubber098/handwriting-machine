import Vision
import ImageIO
import Foundation
// Apple Vision OCR for hw.notebook.ocr. Usage: vision_ocr <lang> <image>... One JSON line per word:
// file, line, text, conf, box (x, y, w, h in pixels, y down).
let args = Array(CommandLine.arguments.dropFirst())
let lang = args[0]
for path in args.dropFirst() {
    guard let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil),
          let cg = CGImageSourceCreateImageAtIndex(src, 0, nil) else { FileHandle.standardError.write("cannot read \(path)\n".data(using: .utf8)!); continue }
    let r = VNRecognizeTextRequest()
    r.recognitionLanguages = [lang]; r.recognitionLevel = .accurate; r.usesLanguageCorrection = true
    try? VNImageRequestHandler(cgImage: cg).perform([r])
    let W = Double(cg.width), H = Double(cg.height)
    for (li, o) in (r.results ?? []).enumerated() {
        guard let c = o.topCandidates(1).first else { continue }
        let s = c.string
        var i = s.startIndex
        for w in s.split(separator: " ", omittingEmptySubsequences: true) {
            let rg = s.range(of: w, range: i..<s.endIndex)!; i = rg.upperBound
            guard let bb = try? c.boundingBox(for: rg)?.boundingBox else { continue }
            let d: [String: Any] = ["file": path, "line": li, "text": String(w), "conf": c.confidence,
                "box": [bb.minX * W, (1 - bb.maxY) * H, bb.width * W, bb.height * H]]
            print(String(data: try! JSONSerialization.data(withJSONObject: d), encoding: .utf8)!)
        }
    }
}
