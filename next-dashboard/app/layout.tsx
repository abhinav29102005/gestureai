import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "GesturAI // Neo-Brutalist ML & Pattern Recognition Suite",
  description:
    "Static, backend-free Machine Learning & Statistical Pattern Recognition analytics suite for 8-axis human activity recognition on WISDM v2.0.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="anonymous" />
        <link
          href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700;800&family=Space+Grotesk:wght@400;500;600;700&display=swap"
          rel="stylesheet"
        />
      </head>
      <body>{children}</body>
    </html>
  );
}
