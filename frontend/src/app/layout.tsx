import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "WarisAI — Evidence-Grounded Islamic Inheritance QA",
  description:
    "Sistem tanya jawab edukatif hukum kewarisan Islam Indonesia berbasis Hybrid RAG (structure-aware) dan verifikasi bukti.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="id">
      <body>{children}</body>
    </html>
  );
}
