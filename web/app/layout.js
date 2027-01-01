import "./globals.css";

export const metadata = {
  title: "Fake News Detection with BERT",
  description:
    "Check whether news looks REAL or FAKE from text, image, video, or voice using a fine-tuned BERT model.",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
