---
doc_id: cbn-cyber-psp
title: CBN Risk-Based Cybersecurity Framework for Payment Service Providers (sample summary)
issuer: Central Bank of Nigeria
doc_type: guideline
effective_date: "2023-01-01"
source_url: https://www.cbn.gov.ng/Out/2022/PSMD/Exposure%20Draft%20-%20Risk%20Based%20Cybersecurity%20Framework.pdf
authoritative: false
---

# NOTICE — SAMPLE DOCUMENT, NOT THE ISSUED FRAMEWORK

This file is a structured **summary written for testing this retrieval system**. It is
not the Central Bank of Nigeria's framework and it is not verbatim text. Timelines and
requirements are approximate. Replace it with the official PDF before using this system
for real work; see `MANUAL_SOURCES.md`.

## 1. Purpose

This Framework establishes the minimum cybersecurity requirements for payment service
providers licensed by the Central Bank of Nigeria. It adopts a risk-based approach, so
that the depth of controls a payment service provider implements is proportionate to
the nature, size, complexity and risk profile of its operations.

## 2. Scope

This Framework applies to payment service providers, including switching and processing
companies, mobile money operators, payment solution service providers, payment terminal
service providers, super-agents, payment service banks, and any other institution
licensed by the Central Bank to provide payment services.

## 3. Cybersecurity governance

The board of directors of a payment service provider has ultimate responsibility for
the institution's cybersecurity posture. The board shall approve the cybersecurity
strategy and policy, review them at least annually, and ensure that adequate resources
are allocated to their implementation.

A payment service provider shall appoint a Chief Information Security Officer who shall
be responsible for the day-to-day implementation of the cybersecurity programme. The
Chief Information Security Officer shall report to the board or a board committee, and
shall be independent of the information technology function to avoid a conflict between
building systems and assuring their security.

## 4. Cybersecurity policy and strategy

A payment service provider shall document a cybersecurity policy that addresses asset
management, access control, cryptography, physical and environmental security,
operations security, communications security, system acquisition and development,
supplier relationships, incident management, business continuity and compliance.

The policy shall be communicated to all employees and relevant third parties, and
compliance with it shall be monitored and reported to the board at least half-yearly.

## 5. Cyber risk management

A payment service provider shall establish a cyber risk management process comprising
identification of information assets and the threats to them, assessment of the
likelihood and impact of those threats, treatment of the assessed risks, and ongoing
monitoring and review.

A cyber risk assessment shall be conducted at least annually, and additionally whenever
there is a material change to the institution's systems, products, or threat
environment. Residual risks that exceed the institution's risk appetite shall be
escalated to the board for acceptance or further treatment.

## 6. Access control and identity management

A payment service provider shall implement role-based access control on the principle of
least privilege, and shall review user access rights at least quarterly.

Multi-factor authentication shall be implemented for all privileged accounts, for remote
access to the institution's network, and for customer-facing channels that permit the
movement of funds.

Privileged and administrative accounts shall be individually attributable; the use of
shared or generic administrative accounts is prohibited. Privileged session activity
shall be logged and reviewed.

## 7. Cryptography and data protection

A payment service provider shall encrypt sensitive data in transit and at rest using
algorithms and key lengths that are current and not deprecated. Cryptographic keys shall
be managed through their full lifecycle, including generation, distribution, storage,
rotation, and destruction.

Payment card data shall be handled in accordance with the Payment Card Industry Data
Security Standard. Personal data shall be handled in accordance with the Nigeria Data
Protection Act and the regulations made under it.

## 8. Security operations and monitoring

A payment service provider shall implement continuous monitoring of its network,
systems and applications for security events, and shall retain security logs for a
minimum of twelve months in a form that prevents tampering.

The institution shall maintain, directly or through a service provider, a capability to
detect, triage and respond to security events on a twenty-four hour basis.

## 9. Vulnerability management and testing

A payment service provider shall conduct vulnerability assessments of its
internet-facing and internal systems at least quarterly, and shall conduct penetration
testing at least annually and after any material change to its infrastructure or
applications.

Critical and high-severity vulnerabilities shall be remediated within timelines defined
in the institution's policy, and shall in any case be tracked to closure with
compensating controls documented where immediate remediation is not possible.

Penetration testing shall be conducted by a party independent of the team responsible
for building and operating the systems being tested.

## 10. Cyber incident management and reporting

A payment service provider shall establish a documented cyber incident response plan
that defines incident classification, roles and responsibilities, escalation paths,
containment and recovery procedures, and internal and external communication.

A payment service provider shall report a major cyber incident to the Director of the
Payments System Management Department of the Central Bank of Nigeria **within 24 hours**
of detection. The initial report shall describe the nature of the incident, the systems
and services affected, the estimated number of customers affected, and the immediate
containment actions taken.

A detailed follow-up report shall be submitted within seven days of the initial report,
setting out the root cause, the full impact, the remediation completed and planned, and
the lessons learned.

A major cyber incident includes any incident that results in unauthorised access to
customer data, disruption of a payment service for more than a defined period, financial
loss above the institution's materiality threshold, or that attracts or is likely to
attract significant public attention.

Where the incident involves a personal data breach, reporting under this Framework does
not displace the separate obligation to notify the Nigeria Data Protection Commission
under the Nigeria Data Protection Act.

The incident response plan shall be tested at least annually through a simulation
exercise, and the results of the test shall be reported to the board.

## 11. Business continuity and disaster recovery

A payment service provider shall maintain a business continuity plan and a disaster
recovery plan that address cyber incidents, including ransomware and destructive
attacks. Recovery time objectives and recovery point objectives shall be defined for
each critical service and shall be tested at least annually.

Backups of critical data shall be taken regularly, stored in a manner that is isolated
from the production environment, and tested for restorability at least annually.

## 12. Third-party and outsourcing risk

A payment service provider remains responsible for the security of functions it
outsources. Before engaging a third party that will access, process or store the
institution's data, the institution shall conduct due diligence on the third party's
security posture, and shall document security requirements in the contract, including
the right to audit, incident notification obligations, and data handling and return or
destruction on termination.

Third-party security posture shall be reassessed at least annually for critical service
providers.

## 13. Security awareness

A payment service provider shall provide cybersecurity awareness training to all
employees on induction and at least annually thereafter, and shall conduct periodic
phishing simulation exercises. Awareness material shall also be provided to customers on
the safe use of the institution's payment channels.

## 14. Compliance, audit and returns

The internal audit function of a payment service provider shall include cybersecurity in
its audit plan and shall report findings to the board audit committee.

A payment service provider shall submit to the Central Bank of Nigeria a half-yearly
cybersecurity compliance return in the prescribed format, and shall submit its annual
penetration test summary report within 30 days of the conclusion of the test.

## 15. Sanctions

Failure to comply with this Framework attracts the penalties prescribed under the Banks
and Other Financial Institutions Act and applicable Central Bank circulars, which may
include monetary penalties, restriction of the institution's operations, or revocation
of its licence in persistent cases.
