export default function PdfDownload({ url }) {
  return (
    <a className="download-link" href={url} download>
      📄 Download PDF Catalog
    </a>
  );
}
