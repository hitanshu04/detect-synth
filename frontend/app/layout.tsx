import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Detect-Synth | Security Operations Console",
  description:
    "Real-time telephony voice deepfake detection firewall. Monitor live calls for synthetic speech attacks with explainable AI.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
