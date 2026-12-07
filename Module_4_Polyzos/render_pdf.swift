// AI-generated code (ChatGPT): macOS PDF-to-image rendering helper.
import Foundation
import AppKit
import PDFKit

// Render the requested PDF pages into raster PNGs. Page numbers are one-based.
guard CommandLine.arguments.count == 6 else {
    fatalError("Usage: render_pdf input.pdf output_directory first_page last_page dpi")
}
let args = CommandLine.arguments
let input = URL(fileURLWithPath: args[1])
let output = URL(fileURLWithPath: args[2], isDirectory: true)
guard let document = PDFDocument(url: input), let first = Int(args[3]),
      let last = Int(args[4]), let dpi = Double(args[5]), dpi > 0 else {
    fatalError("Invalid PDF or arguments")
}
try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
let end = last == 0 ? document.pageCount : min(last, document.pageCount)
guard first > 0, first <= end else { fatalError("Invalid page range") }
for number in first...end {
    guard let page = document.page(at: number - 1) else { continue }
    let bounds = page.bounds(for: .mediaBox)
    let scale = dpi / 72.0
    let image = page.thumbnail(of: NSSize(width: bounds.width * scale, height: bounds.height * scale), for: .mediaBox)
    guard let tiff = image.tiffRepresentation, let rep = NSBitmapImageRep(data: tiff),
          let png = rep.representation(using: .png, properties: [:]) else {
        fatalError("Could not render page \(number)")
    }
    try png.write(to: output.appendingPathComponent(String(format: "page_%03d.png", number)))
}
