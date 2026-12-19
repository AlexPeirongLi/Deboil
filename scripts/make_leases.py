"""Write the self-written rental agreements used by the demo in the README.

Every lease is a Markdown file with one numbered heading per clause. Most clauses
end with the same breach paragraph, which is the boilerplate deboil should find.

    python scripts/make_leases.py examples/leases
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

LEASE_COUNT = 28
CLAUSES_PER_LEASE = 10

BREACH = (
    "What happens if this clause is broken: if the Tenant breaches this clause, or keeps "
    "a pet, smokes, sublets or alters the property without the Landlord's written "
    "permission and keeps doing so after notice, the Landlord may require the breach to "
    "be remedied within fourteen (14) days, may terminate this Agreement if it is not "
    "remedied, and may recover from the Tenant all costs, losses and reasonable legal "
    "fees that result. Any sum owed under this paragraph is payable on demand, may be "
    "deducted from the deposit, and does not limit any other right or remedy of the "
    "Landlord under this Agreement or at law. A failure or delay in enforcing this "
    "paragraph is not a waiver, and notices under it are valid when sent by email to the "
    "address given in Schedule 2."
)

TENANTS = [
    "Ana Ribeiro",
    "Tom Hale",
    "Mei Lin",
    "Omar Haddad",
    "Priya Nair",
    "Jon Berg",
    "Sara Costa",
    "Luis Ortega",
    "Hana Sato",
    "Ella Moore",
    "Ravi Shah",
    "Nora Klein",
]
STREETS = [
    "Elm Street",
    "Harbour Road",
    "Mill Lane",
    "Station Avenue",
    "Cedar Close",
    "Quarry Hill",
    "Market Row",
    "Orchard Way",
    "Bridge Street",
    "Linden Court",
]

CLAUSES: dict[str, list[list[str]]] = {
    "Rent": [
        [
            "The rent is {rent} a month.",
            "Monthly rent is set at {rent}.",
            "The Tenant pays {rent} each month.",
            "Rent: {rent} per calendar month.",
            "The agreed rent comes to {rent} monthly.",
            "Each month the Tenant owes {rent} in rent.",
            "Rent stands at {rent} for each month of the term.",
        ],
        [
            "It falls due on the {day} day of the month",
            "Payment is expected by the {day} of every month",
            "It must reach the Landlord's account by the {day}",
            "It is payable in advance on the {day}",
            "The due date is the {day} of each month",
            "It should arrive no later than the {day}",
            "It may be paid early",
        ],
        [
            "by bank transfer.",
            "by standing order.",
            "and late payments carry a {fee} charge.",
            "with a {fee} fee after seven days.",
            "into the account shown in Schedule 1.",
            "unless both sides agree otherwise by email.",
            "through the letting agent.",
        ],
    ],
    "Deposit": [
        [
            "A deposit of {deposit} is paid before the keys are handed over.",
            "The Tenant lodges {deposit} as security.",
            "Security money of {deposit} is held for the tenancy.",
            "Before moving in, the Tenant hands over a {deposit} bond.",
            "The bond is {deposit}.",
            "A refundable sum of {deposit} secures the Tenant's obligations.",
            "The occupier provides {deposit} up front.",
        ],
        [
            "It sits in a government-approved scheme",
            "The Landlord keeps it in a separate client account",
            "An approved custodial service holds it",
            "It is registered within thirty days",
            "The money stays in a ring-fenced account",
            "A protection certificate is issued for it",
            "A deposit reference number is sent by email",
        ],
        [
            "and comes back within ten days of check-out.",
            "less any cost of cleaning or damage.",
            "with interest if the scheme pays any.",
            "after the final inspection.",
            "once the keys are returned.",
            "minus unpaid bills, with an itemised list.",
            "after both sides sign the inventory.",
        ],
    ],
    "Use of the property": [
        [
            "The flat at {address} is for private living only.",
            "{address} is let as one household's home.",
            "Only residential use of {address} is permitted.",
            "The Tenant lives at {address} as a home, not an office.",
            "Occupation of {address} is limited to the household named above.",
            "{address} may serve only as a dwelling.",
            "{address} is rented purely as living space.",
        ],
        [
            "At most {people} adults may stay there",
            "Overnight guests are fine for short visits",
            "No trade may be carried on from the premises",
            "Customers may not visit for business",
            "Working from home on a laptop is acceptable",
            "Nobody outside the household may move in",
            "Airbnb guests are never accepted",
        ],
        [
            "for longer than two weeks.",
            "without telling the Landlord.",
            "in any calendar year.",
            "at any time.",
            "except family members.",
            "while this lease lasts.",
            "under any circumstances.",
        ],
    ],
    "Pets": [
        [
            "No pet may live at the property",
            "A single pet cat is welcome",
            "A pet bird in a cage is acceptable",
            "Pet dogs are not allowed",
            "Pets of any kind are excluded",
            "One well-behaved pet dog may stay",
            "A pet rabbit kept in a hutch is fine",
        ],
        [
            "unless the owner gives permission beforehand",
            "provided it is neutered and vaccinated",
            "with permission, as long as the neighbours are not disturbed",
            "apart from fish in an indoor tank",
            "though assistance animals are always permitted",
            "if the Tenant holds pet liability cover",
            "once permission is asked for in writing",
        ],
        [
            "and the carpets are professionally cleaned on departure.",
            "and any scratches to doors are repaired.",
            "and flea treatment is carried out each spring.",
            "and no animal is left alone overnight.",
            "and litter is never put in the recycling bins.",
            "and the garden is kept free of droppings.",
            "and the hutch is cleaned weekly.",
        ],
    ],
    "Repairs": [
        [
            "The Landlord looks after the roof, walls and boiler.",
            "Structural repairs are the owner's job.",
            "Heating and hot water are maintained by the Landlord.",
            "The owner fixes leaks, wiring and drains.",
            "Major repairs fall to the Landlord.",
            "The Landlord services the boiler every year.",
            "Gutters are cleared by the owner each autumn.",
        ],
        [
            "Small jobs under {small} are for the occupier",
            "Blocked sinks caused by misuse are charged back",
            "Any fault should be reported within two days",
            "Contractors get access on 24 hours' notice",
            "Urgent leaks may be repaired straight away",
            "Light bulbs and fuses are replaced by the occupier",
            "Damage from negligence is billed",
        ],
        [
            "and receipts are kept.",
            "through the online portal.",
            "by phone or text.",
            "during working hours.",
            "with photos where possible.",
            "at the occupier's cost.",
            "within a reasonable time.",
        ],
    ],
    "Utilities": [
        [
            "Electricity and gas are in the occupier's name.",
            "Water is included in the rent.",
            "The occupier pays council tax from day one.",
            "Broadband is chosen and paid by the occupier.",
            "Heating costs are shared with the flat upstairs.",
            "All energy bills are paid directly to suppliers.",
            "A smart meter is already fitted.",
        ],
        [
            "Meter readings are taken at the start",
            "Suppliers are told of the move within a week",
            "Prepayment meters may not be installed",
            "Switching provider is allowed",
            "Final bills are settled before leaving",
            "Debts left on accounts are deducted",
            "Water rates are paid quarterly",
        ],
        [
            "and at the end.",
            "with copies sent to the owner.",
            "without asking first.",
            "if the owner is informed.",
            "from the deposit.",
            "in writing.",
            "via direct debit.",
        ],
    ],
    "Subletting": [
        [
            "Sub-letting is forbidden.",
            "Lodgers need approval in writing.",
            "Short holiday lets are not allowed.",
            "Assigning the lease to another person is prohibited.",
            "Rooms may not be rented out separately.",
            "Holiday rental websites may not be used.",
            "Taking paying guests is not permitted.",
        ],
        [
            "A partner may move in",
            "Students may share",
            "A replacement occupier may be proposed",
            "Friends may house-sit",
            "Relatives may stay",
            "A lodger may be accepted",
            "An au pair may live in",
        ],
        [
            "after a reference check.",
            "for up to a month.",
            "if the owner consents.",
            "subject to the mortgage lender.",
            "once the insurer has been told.",
            "only with a new contract.",
            "provided the household stays the same.",
        ],
    ],
    "Noise": [
        [
            "Quiet hours run from 11 pm to 7 am.",
            "Loud parties are banned.",
            "Music must be kept at a reasonable volume.",
            "Drums and amplifiers are not permitted.",
            "Washing machines should not run late at night.",
            "Hard shoes should be removed on wooden floors.",
            "Barking dogs and slamming doors count as nuisance.",
        ],
        [
            "Neighbours' complaints are taken seriously",
            "Pianos may be played in the afternoon",
            "Gatherings end by midnight",
            "Building work is limited to weekdays",
            "The balcony is not for speakers",
            "Televisions are kept away from shared walls",
            "Fireworks are not set off in the yard",
        ],
        [
            "throughout the year.",
            "even at weekends.",
            "during exam season.",
            "by agreement with the residents' association.",
            "as set out in the house rules.",
            "in every room.",
            "on public holidays too.",
        ],
    ],
    "Smoking": [
        [
            "Smoking indoors is banned.",
            "Vaping is treated like smoking.",
            "Cigarettes may be smoked only outdoors.",
            "The flat is a smoke-free home.",
            "Pipes and cigars are not allowed inside.",
            "Smoking on the balcony is prohibited.",
            "Shisha pipes are not used anywhere on site.",
        ],
        [
            "Smoke detectors must stay connected",
            "Ash may not be thrown from windows",
            "Guests follow the same rule",
            "Stained ceilings are repainted",
            "Odour removal is charged",
            "Candles and incense are limited",
            "Windows are opened for ventilation",
        ],
        [
            "at all times.",
            "at the occupier's expense.",
            "after moving out.",
            "near the communal stairs.",
            "in the bedrooms.",
            "without exception.",
            "whatever the weather.",
        ],
    ],
    "Alterations": [
        [
            "Walls may not be painted a new colour",
            "Shelves may not be drilled into tiles",
            "Locks may not be changed",
            "Satellite dishes may not be fitted",
            "Carpets may not be lifted",
            "Kitchen units may not be replaced",
            "Radiators may not be moved",
        ],
        [
            "unless approved in advance,",
            "without a signed variation,",
            "except by a licensed tradesperson,",
            "before a site visit,",
            "until the freeholder agrees,",
            "without planning consent,",
            "without the managing agent's sign-off,",
        ],
        [
            "and the original state is restored at the end.",
            "and small picture hooks remain fine.",
            "and any new key is copied to the owner.",
            "and fixtures stay with the building.",
            "and paint samples are agreed first.",
            "and old fittings are stored safely.",
            "and the work is inspected afterwards.",
        ],
    ],
    "Insurance": [
        [
            "The building is insured by the owner.",
            "Contents cover is the occupier's responsibility.",
            "Liability insurance of {cover} is required.",
            "Belongings are not covered by the owner's policy.",
            "Accidental damage cover is recommended.",
            "The owner's policy excludes the occupier's bicycles.",
            "Flood cover is arranged by the owner.",
        ],
        [
            "Proof of cover is shown",
            "Claims are reported promptly",
            "The insurer's terms are followed",
            "Valuables are listed",
            "Excess payments are met by whoever caused the loss",
            "Policy renewals are confirmed",
            "Lost keys are claimed under the occupier's policy",
        ],
        [
            "on request.",
            "within a week.",
            "each year.",
            "in full.",
            "to the agent.",
            "before move-in.",
            "if the policy allows.",
        ],
    ],
    "Parking": [
        [
            "Parking bay {space} comes with the flat.",
            "No parking is provided.",
            "A resident's permit is available from the council.",
            "The garage is included.",
            "Street parking only.",
            "One space in the rear courtyard is allocated.",
            "Two tandem spaces are let with the house.",
        ],
        [
            "Caravans and boats are not stored there",
            "Electric car charging is allowed",
            "Visitors use the public car park",
            "Motorbikes need a cover",
            "Bicycles go in the shared store",
            "Untaxed vehicles are towed",
            "Vans over 3.5 tonnes are excluded",
        ],
        [
            "by arrangement.",
            "at the owner's discretion.",
            "after notice.",
            "free of charge.",
            "for a small fee.",
            "under the estate rules.",
            "without exception.",
        ],
    ],
    "Ending the tenancy": [
        [
            "The fixed term is {months} months.",
            "Either side may end the lease after {months} months.",
            "A break clause applies at month {months}.",
            "The tenancy rolls on monthly after {months} months.",
            "Early exit is possible after {months} months.",
            "The first {months} months are binding.",
            "After {months} months the lease ends automatically.",
        ],
        [
            "Two months' notice is needed",
            "Notice is given in writing",
            "A replacement occupier may take over",
            "The flat is handed back clean",
            "All keys are returned",
            "A check-out report is prepared",
            "Meter readings are taken on departure",
        ],
        [
            "before the end date.",
            "on the last day.",
            "with both parties present.",
            "by recorded post.",
            "within the notice period.",
            "during the final week.",
            "by the agent.",
        ],
    ],
    "Garden": [
        [
            "The lawn is mown in summer by the occupier.",
            "A gardener visits monthly.",
            "The garden is shared with the ground floor.",
            "Trees may not be cut down.",
            "Bins are kept behind the side gate.",
            "Barbecues are allowed on the patio.",
            "Vegetable beds may be planted.",
        ],
        [
            "Hedges are trimmed",
            "Weeds are cleared",
            "Leaves are swept",
            "Ponds are kept fenced",
            "Sheds stay locked",
            "Patio furniture is stored",
            "Hoses are put away",
        ],
        [
            "twice a year.",
            "in autumn.",
            "each season.",
            "for safety.",
            "over winter.",
            "when needed.",
            "at the end of summer.",
        ],
    ],
}

WITH_BREACH = {
    "Use of the property",
    "Subletting",
    "Noise",
    "Smoking",
    "Alterations",
    "Garden",
    "Parking",
    "Utilities",
}


def money(amount: int) -> str:
    return f"£{amount:,}"


class Deck:
    """Deals items in shuffled rounds, so each one is used about equally often."""

    def __init__(self, items: list[str], chooser: random.Random) -> None:
        self.items = items
        self.chooser = chooser
        self.pile: list[str] = []

    def deal(self) -> str:
        if not self.pile:
            self.pile = self.items[:]
            self.chooser.shuffle(self.pile)
        return self.pile.pop()

    def deal_distinct(self, count: int) -> list[str]:
        dealt: list[str] = []
        while len(dealt) < count:
            item = self.deal()
            if item not in dealt:
                dealt.append(item)
        return dealt


def lease(number: int, chooser: random.Random, topics: Deck, parts: dict[str, list[Deck]]) -> str:
    rent = chooser.randrange(800, 2600, 25)
    values = {
        "rent": money(rent),
        "deposit": money(rent * 2),
        "fee": money(chooser.choice([25, 30, 40, 50])),
        "day": chooser.choice(["first", "fifth", "tenth", "fifteenth"]),
        "address": f"{chooser.randint(2, 180)} {chooser.choice(STREETS)}",
        "people": chooser.choice(["two", "three", "four"]),
        "small": money(chooser.choice([50, 75, 100, 150])),
        "cover": money(chooser.choice([100_000, 250_000, 500_000])),
        "space": chooser.randint(1, 40),
        "months": chooser.choice([6, 12, 18, 24]),
    }
    chosen = sorted(topics.deal_distinct(CLAUSES_PER_LEASE), key=list(CLAUSES).index)
    lines = [
        f"# Residential tenancy agreement {number:02d}",
        "",
        f"Between the Landlord and {chooser.choice(TENANTS)} (the Tenant).",
    ]
    for clause_number, topic in enumerate(chosen, 1):
        body = " ".join(deck.deal() for deck in parts[topic]).format(**values)
        if topic in WITH_BREACH:
            body = f"{body} {BREACH}"
        lines += ["", f"## {clause_number}. {topic}", "", body]
    return "\n".join(lines) + "\n"


def main(folder: str) -> None:
    target = Path(folder)
    target.mkdir(parents=True, exist_ok=True)
    chooser = random.Random(2027)
    topics = Deck(list(CLAUSES), chooser)
    parts = {topic: [Deck(options, chooser) for options in CLAUSES[topic]] for topic in CLAUSES}
    for number in range(1, LEASE_COUNT + 1):
        text = lease(number, chooser, topics, parts)
        (target / f"lease-{number:02d}.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "examples/leases")
