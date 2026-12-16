# Reference
## betas
<details><summary><code>client.betas.<a href="src/paid/betas/client.py">list</a>() -&gt; AsyncHttpResponse[BetaList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Lists the betas this account can use: private betas it is enrolled in, every public beta, and any beta that became GA in a later version than the one this request uses, which still needs its header on this version. Enrollment is set separately for sandbox and live accounts. Opt a request in by sending the `header` value in `Paid-Beta`.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.betas.list()

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

## ApiVersion
<details><summary><code>client.api_version.<a href="src/paid/api_version/client.py">get</a>() -&gt; AsyncHttpResponse[ApiVersionState]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Returns the version this account is pinned to, the latest version, and whether the last upgrade can still be rolled back.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.api_version.get()

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.api_version.<a href="src/paid/api_version/client.py">update</a>(...) -&gt; AsyncHttpResponse[ApiVersionState]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Upgrades the account's pinned version, or rolls it back to the version it replaced within 72 hours of the upgrade. Test a version on a single request with the `Paid-Version` header before changing the pin. Requires a full-access key.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.api_version.update(
    version="2026-11-01",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**version:** `str` — A newer version to upgrade to, or the previous version to roll back to within 72 hours of an upgrade.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

## customers
<details><summary><code>client.customers.<a href="src/paid/customers/client.py">list</a>(...) -&gt; AsyncPager[Customer, CustomerList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Lists customers newest first. Archived customers are left out unless `includeArchived` is `true`.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.customers.list()
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page. Omit it for the first page.
    
</dd>
</dl>

<dl>
<dd>

**email:** `typing.Optional[str]` — Only customers with this email, ignoring case.
    
</dd>
</dl>

<dl>
<dd>

**expand:** `typing.Optional[
    typing.Union[
        ListCustomersRequestExpandItem,
        typing.Sequence[ListCustomersRequestExpandItem],
    ]
]` — References to return as full objects instead of IDs. Repeat it for several, up to 4. A reference that cannot be read with this key stays an ID.
    
</dd>
</dl>

<dl>
<dd>

**external_id:** `typing.Optional[str]` — Only the customer with this external ID, ignoring case.
    
</dd>
</dl>

<dl>
<dd>

**include_archived:** `typing.Optional[ListCustomersRequestIncludeArchived]` — Pass `true` to include archived objects.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**parent:** `typing.Optional[str]` — Only the direct children of this customer, by `cus_` ID, `externalId` or alias.
    
</dd>
</dl>

<dl>
<dd>

**segment:** `typing.Optional[str]` — Only customers in this segment, by key or `seg_` ID.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.customers.<a href="src/paid/customers/client.py">create</a>(...) -&gt; AsyncHttpResponse[Customer]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Creates a customer to bill. An `externalId` that a customer already holds, whatever created it, or that is an alias or unit ID, is `resource_exists`; the error's `existingId` is the `cus_` ID of the customer that holds it, as its own ID, an alias, a unit ID or an ID its usage named, so you can update or use it instead.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.customers.create(
    name="Northwind Traders",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**name:** `str` — Display name, shown on invoices and value receipts.
    
</dd>
</dl>

<dl>
<dd>

**address:** `typing.Optional[AddressInput]` 
    
</dd>
</dl>

<dl>
<dd>

**currency:** `typing.Optional[str]` — The customer's preferred currency, as a lowercase ISO 4217 code: any currency Paid supports (`currencies.list`). Used for customer-facing reporting, such as the totals in the customer portal, never to bill: each order names its own currency. Defaults to the account's default currency.
    
</dd>
</dl>

<dl>
<dd>

**email:** `typing.Optional[str]` — The customer's email of record: the buyer's email on e-invoices, the checkout prefill, and where payment receipts and value-rate verdicts are emailed. Paid doesn't send invoices to it: invoices go to the customer's contacts.
    
</dd>
</dl>

<dl>
<dd>

**external_id:** `typing.Optional[str]` — Your ID for the customer, 1 to 255 characters. Unique on your account, ignoring letter case, together with every alias. Events and other resources can name the customer by it; prefer the `cus_` ID for long-lived integrations.
    
</dd>
</dl>

<dl>
<dd>

**legal_name:** `typing.Optional[str]` — Legal entity name for invoices, when it differs from `name`.
    
</dd>
</dl>

<dl>
<dd>

**metadata:** `typing.Optional[typing.Dict[str, str]]` — String key-value pairs of your own, up to 500 characters per value. Always updatable.
    
</dd>
</dl>

<dl>
<dd>

**parent:** `typing.Optional[str]` — The customer this one belongs to, such as a subsidiary's group: its `cus_` ID, your `externalId` or one of its aliases, or null to remove it. One level only: a parent cannot have a parent. A child's new orders bill the parent unless `billTo` says otherwise.
    
</dd>
</dl>

<dl>
<dd>

**phone:** `typing.Optional[str]` — The customer's phone number of record.
    
</dd>
</dl>

<dl>
<dd>

**segments:** `typing.Optional[typing.Sequence[str]]` — The segments the customer starts in, by key or `seg_` ID. A segment named twice counts once. At most 20 segments after that; each must exist and not be archived.
    
</dd>
</dl>

<dl>
<dd>

**tax_exempt_status:** `typing.Optional[CreateCustomerRequestTaxExemptStatus]` — `none`: taxed as usual. `exempt`: invoices carry no tax, and the tax provider is told the customer is exempt. `reverse`: reverse charge, for a business customer that accounts for VAT itself; the customer's VAT number is sent to the tax provider, which applies reverse charge where the rules allow, and the customer needs a VAT entry in `taxIds`. GST reverse charge is not supported yet. A change applies to invoices issued afterwards. More values may be added.
    
</dd>
</dl>

<dl>
<dd>

**tax_ids:** `typing.Optional[typing.Sequence[CustomerTaxId]]` — Up to 5 tax IDs, shown on invoices.
    
</dd>
</dl>

<dl>
<dd>

**website:** `typing.Optional[str]` — The customer's website.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.customers.<a href="src/paid/customers/client.py">search</a>(...) -&gt; AsyncPager[Customer, CustomerList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Finds customers by conditions on their fields, such as part of a `name`, `email` or `externalId`, with `or` groups, and returns them as the list does: a page, newest first. Every entry of `filters` must hold. Archived customers are left out unless `includeArchived` is `true`. A read, sent as a POST because the conditions are a structured body: it creates nothing and is safe to retry. Use `customers.list` when a list filter is all you need.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid, SearchCustomersCondition, SearchCustomersGroup

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.customers.search(
    filters=[
        SearchCustomersCondition(
            field="createdAt",
            op="gte",
            values=["2026-01-01T00:00:00Z"],
        ),
        SearchCustomersGroup(
            or_=[
                SearchCustomersCondition(
                    field="name",
                    op="contains",
                    values=["northwind"],
                ),
                SearchCustomersCondition(
                    field="email",
                    op="contains",
                    values=["northwind"],
                ),
                SearchCustomersCondition(
                    field="externalId",
                    op="eq",
                    values=["northwind"],
                ),
            ],
        ),
    ],
    limit=20,
)
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page, sent with the same `filters`. Leave it out, or send null, for the first page.
    
</dd>
</dl>

<dl>
<dd>

**filters:** `typing.Optional[typing.Sequence[SearchCustomersRequestFiltersItem]]` — Up to 20 entries, every one of which must hold: a condition `{ field, op, values }`, or a group `{ "or": [conditions] }` that holds when at least one of its conditions does. Leave it out, or send `[]`, to match every object, as the list does.
    
</dd>
</dl>

<dl>
<dd>

**include_archived:** `typing.Optional[bool]` — `true` to include archived objects. `false`, or leaving it out, leaves them out, as the list does.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.customers.<a href="src/paid/customers/client.py">retrieve</a>(...) -&gt; AsyncHttpResponse[Customer]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Returns one customer, archived or not. `{customer}` takes the customer's `cus_` ID, your `externalId`, or one of its aliases. A value starting `cus_` is tried as a Paid ID first.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.customers.retrieve(
    customer="cus_8HqL2xT",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**customer:** `str` — The customer's `cus_` ID, your `externalId`, or one of its aliases.
    
</dd>
</dl>

<dl>
<dd>

**expand:** `typing.Optional[
    typing.Union[
        RetrieveCustomersRequestExpandItem,
        typing.Sequence[RetrieveCustomersRequestExpandItem],
    ]
]` — References to return as full objects instead of IDs. Repeat it for several, up to 4. A reference that cannot be read with this key stays an ID.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.customers.<a href="src/paid/customers/client.py">update</a>(...) -&gt; AsyncHttpResponse[Customer]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Changes only the fields sent. Send null to clear an optional field. `{customer}` takes the customer's `cus_` ID, your `externalId`, or one of its aliases. A value starting `cus_` is tried as a Paid ID first.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.customers.update(
    customer="cus_8HqL2xT",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**customer:** `str` — The customer's `cus_` ID, your `externalId`, or one of its aliases.
    
</dd>
</dl>

<dl>
<dd>

**address:** `typing.Optional[AddressInput]` 
    
</dd>
</dl>

<dl>
<dd>

**add_segments:** `typing.Optional[typing.Sequence[str]]` — Segments to put the customer in, by key or `seg_` ID. One it is already in is skipped, and a segment named twice counts once. Each must exist and not be archived, and the customer can be in at most 20 segments after the change.
    
</dd>
</dl>

<dl>
<dd>

**churned_at:** `typing.Optional[dt.datetime]` — When the customer churned, or null to clear it.
    
</dd>
</dl>

<dl>
<dd>

**currency:** `typing.Optional[str]` — The customer's preferred currency, as a lowercase ISO 4217 code: any currency Paid supports (`currencies.list`). Used for customer-facing reporting, such as the totals in the customer portal, never to bill: each order names its own currency. Can change at any time: the customer's existing orders and invoices keep their own currency.
    
</dd>
</dl>

<dl>
<dd>

**default_payment_method:** `typing.Optional[str]` — A `pm_` payment method of this customer's to make the default, or null to clear it, so nothing is charged. Needs `Paid-Beta: payments=v1`.
    
</dd>
</dl>

<dl>
<dd>

**email:** `typing.Optional[str]` — The customer's email of record: the buyer's email on e-invoices, the checkout prefill, and where payment receipts and value-rate verdicts are emailed. Paid doesn't send invoices to it: invoices go to the customer's contacts.
    
</dd>
</dl>

<dl>
<dd>

**external_id:** `typing.Optional[str]` — A new ID of your own for the customer, or null to clear it. The old ID stays reserved as an alias of this customer, and the response carries `Paid-Warning: external_id_changed`.
    
</dd>
</dl>

<dl>
<dd>

**legal_name:** `typing.Optional[str]` — Legal entity name for invoices, when it differs from `name`.
    
</dd>
</dl>

<dl>
<dd>

**metadata:** `typing.Optional[typing.Dict[str, str]]` — Replaces the customer's metadata.
    
</dd>
</dl>

<dl>
<dd>

**name:** `typing.Optional[str]` — Display name, shown on invoices and value receipts.
    
</dd>
</dl>

<dl>
<dd>

**parent:** `typing.Optional[str]` — The customer this one belongs to: its `cus_` ID, your `externalId` or one of its aliases, or null to remove it. One level only: a parent cannot have a parent. Can be set, changed or removed only while the customer has no order that hasn't ended (`customer_has_active_orders`): an order keeps billing the payer it was created with.
    
</dd>
</dl>

<dl>
<dd>

**phone:** `typing.Optional[str]` — The customer's phone number of record.
    
</dd>
</dl>

<dl>
<dd>

**remove_segments:** `typing.Optional[typing.Sequence[str]]` — Segments to take the customer out of, by key or `seg_` ID. One it is not in, or an archived one, is skipped. Each must exist, and none can also be in `addSegments`.
    
</dd>
</dl>

<dl>
<dd>

**tax_exempt_status:** `typing.Optional[UpdateCustomerRequestTaxExemptStatus]` — `none`: taxed as usual. `exempt`: invoices carry no tax, and the tax provider is told the customer is exempt. `reverse`: reverse charge, for a business customer that accounts for VAT itself; the customer's VAT number is sent to the tax provider, which applies reverse charge where the rules allow, and the customer needs a VAT entry in `taxIds`. GST reverse charge is not supported yet. A change applies to invoices issued afterwards. More values may be added.
    
</dd>
</dl>

<dl>
<dd>

**tax_ids:** `typing.Optional[typing.Sequence[CustomerTaxId]]` — Replaces the customer's tax IDs. Up to 5.
    
</dd>
</dl>

<dl>
<dd>

**website:** `typing.Optional[str]` — The customer's website.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.customers.<a href="src/paid/customers/client.py">archive</a>(...) -&gt; AsyncHttpResponse[Customer]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Archives the customer. It stays readable and on its invoices, cannot be put on new orders, and keeps its `externalId` reserved. Fails while the customer has an activating, active or paused order. Archiving an archived customer changes nothing. `{customer}` takes the customer's `cus_` ID, your `externalId`, or one of its aliases. A value starting `cus_` is tried as a Paid ID first.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.customers.archive(
    customer="cus_8HqL2xT",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**customer:** `str` — The customer's `cus_` ID, your `externalId`, or one of its aliases.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

## CustomerUnits
<details><summary><code>client.customer_units.<a href="src/paid/customer_units/client.py">list</a>(...) -&gt; AsyncPager[CustomerUnit, CustomerUnitList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Lists the customer's units, newest first, the root included. Archived units are left out unless `includeArchived` is `true`. `parent` limits the list to that unit's direct children and `kind` to one level label. `{customer}` takes the customer's `cus_` ID, your `externalId`, or one of its aliases. `{unit}` takes the unit's `cu_` ID or your unit `externalId`, resolved within that customer; a value starting `cu_` is tried as a Paid ID first.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.customer_units.list(
    customer="cus_4Lp9Hd",
    kind="environment",
    parent="litigation",
)
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**customer:** `str` — The customer's `cus_` ID, your `externalId`, or one of its aliases.
    
</dd>
</dl>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page. Omit it for the first page.
    
</dd>
</dl>

<dl>
<dd>

**include_archived:** `typing.Optional[ListCustomerUnitsRequestIncludeArchived]` — Pass `true` to include archived objects.
    
</dd>
</dl>

<dl>
<dd>

**kind:** `typing.Optional[str]` — Only units with this `kind`, matched exactly.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**parent:** `typing.Optional[str]` — Only the direct children of this unit of the customer: its `cu_` ID or your `externalId`.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.customer_units.<a href="src/paid/customer_units/client.py">create</a>(...) -&gt; AsyncHttpResponse[CustomerUnit]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Creates a unit (a team, department, workspace or environment) under an active unit of the same customer, named in `parent`. A customer created with an `externalId` already has its root; creating a root while the customer has an active one is `root_unit_exists`, so use the root as the `parent`. The `externalId` must be unique across the account, ignoring case, among unit IDs, customer external IDs and aliases; only the root may share its customer's `externalId`. Units nest at most 16 levels deep, the root included. `billable: false` makes the unit and everything under it non-billable, and needs non-billable units enabled on your account. A customer billed per seat can't have units. `{customer}` takes the customer's `cus_` ID, your `externalId`, or one of its aliases. `{unit}` takes the unit's `cu_` ID or your unit `externalId`, resolved within that customer; a value starting `cu_` is tried as a Paid ID first.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.customer_units.create(
    customer="cus_4Lp9Hd",
    external_id="halberd-sandbox",
    name="Sandbox",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**customer:** `str` — The customer's `cus_` ID, your `externalId`, or one of its aliases.
    
</dd>
</dl>

<dl>
<dd>

**external_id:** `str` — Your ID for the unit, unique across your account ignoring letter case, among unit IDs, customer external IDs and aliases. Only the root may share its customer's `externalId`. Can't change. Can't be `.` or `..`.
    
</dd>
</dl>

<dl>
<dd>

**name:** `str` — Shown in the dashboard and reports. Never used to look the unit up.
    
</dd>
</dl>

<dl>
<dd>

**billable:** `typing.Optional[bool]` — Whether usage on the unit is billable. `false` makes the unit, and everything under it, non-billable, and needs non-billable units enabled on your account. The root is always billable, and a change applies to usage received afterwards. Defaults to `true`.
    
</dd>
</dl>

<dl>
<dd>

**kind:** `typing.Optional[str]` — Your label for the unit's level, such as `team`, `environment` or `user`, or null. Paid gives it no meaning. Defaults to null.
    
</dd>
</dl>

<dl>
<dd>

**metadata:** `typing.Optional[typing.Dict[str, str]]` — String key-value pairs of your own, up to 500 characters per value. Always updatable.
    
</dd>
</dl>

<dl>
<dd>

**parent:** `typing.Optional[str]` — The active unit of the same customer to create this one under: its `cu_` ID or your `externalId`. Leave it out, or send null, only to create the root of a customer that has none.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.customer_units.<a href="src/paid/customer_units/client.py">retrieve</a>(...) -&gt; AsyncHttpResponse[CustomerUnit]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Returns one unit, archived or not. `effectiveBillable` is `false` when the unit or any unit above it has `billable: false`. `{customer}` takes the customer's `cus_` ID, your `externalId`, or one of its aliases. `{unit}` takes the unit's `cu_` ID or your unit `externalId`, resolved within that customer; a value starting `cu_` is tried as a Paid ID first.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.customer_units.retrieve(
    customer="cus_4Lp9Hd",
    unit="litigation",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**customer:** `str` — The customer's `cus_` ID, your `externalId`, or one of its aliases.
    
</dd>
</dl>

<dl>
<dd>

**unit:** `str` — The unit's `cu_` ID or your `externalId`, within that customer. A value starting `cu_` is tried as a Paid ID first.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.customer_units.<a href="src/paid/customer_units/client.py">update</a>(...) -&gt; AsyncHttpResponse[CustomerUnit]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Changes only the fields sent; `externalId` can't be changed, and an archived unit can't be changed. Changing `parent` moves the unit with everything under it, and fails for the root or a move under the unit's own subtree; the unit's spend in the running period moves with it toward its new ancestors' spending limits. A change to `billable` applies to usage received afterwards, the root is always billable, and `billable: false` needs non-billable units enabled on your account. `metadata` replaces the whole map, so send every key to keep; it is refused for a unit whose saved metadata holds values other than strings, which a replace would lose. An update that changes nothing returns the unit as it is. `{customer}` takes the customer's `cus_` ID, your `externalId`, or one of its aliases. `{unit}` takes the unit's `cu_` ID or your unit `externalId`, resolved within that customer; a value starting `cu_` is tried as a Paid ID first.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.customer_units.update(
    customer="cus_4Lp9Hd",
    unit="litigation",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**customer:** `str` — The customer's `cus_` ID, your `externalId`, or one of its aliases.
    
</dd>
</dl>

<dl>
<dd>

**unit:** `str` — The unit's `cu_` ID or your `externalId`, within that customer. A value starting `cu_` is tried as a Paid ID first.
    
</dd>
</dl>

<dl>
<dd>

**billable:** `typing.Optional[bool]` — Whether usage on the unit is billable. `false` makes the unit, and everything under it, non-billable, and needs non-billable units enabled on your account. The root is always billable, and a change applies to usage received afterwards.
    
</dd>
</dl>

<dl>
<dd>

**kind:** `typing.Optional[str]` — Your label for the unit's level, such as `team`, `environment` or `user`, or null. Paid gives it no meaning. Null clears it.
    
</dd>
</dl>

<dl>
<dd>

**metadata:** `typing.Optional[typing.Dict[str, str]]` — Replaces the unit's whole metadata map; keys left out are removed. Refused for a unit whose saved metadata holds values other than strings.
    
</dd>
</dl>

<dl>
<dd>

**name:** `typing.Optional[str]` — Shown in the dashboard and reports. Never used to look the unit up.
    
</dd>
</dl>

<dl>
<dd>

**parent:** `typing.Optional[str]` — Moves the unit, with everything under it, under this active unit of the same customer: its `cu_` ID or your `externalId`. The root can't move, and a unit can't move under itself or a unit below it.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.customer_units.<a href="src/paid/customer_units/client.py">archive</a>(...) -&gt; AsyncHttpResponse[CustomerUnit]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Archives the unit. It stays readable and in reports, usage sent to it still lands on it, and its `externalId` stays reserved. Fails while the unit has active units under it (`has_active_children`) or an active spend cap (`has_active_cap`). Archiving an archived unit is `status_conflict`; a retry with the same `Idempotency-Key` replays the first archive's response instead. The root can't be archived (`root_unit_not_archivable`). `{customer}` takes the customer's `cus_` ID, your `externalId`, or one of its aliases. `{unit}` takes the unit's `cu_` ID or your unit `externalId`, resolved within that customer; a value starting `cu_` is tried as a Paid ID first.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.customer_units.archive(
    customer="cus_4Lp9Hd",
    unit="litigation",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**customer:** `str` — The customer's `cus_` ID, your `externalId`, or one of its aliases.
    
</dd>
</dl>

<dl>
<dd>

**unit:** `str` — The unit's `cu_` ID or your `externalId`, within that customer. A value starting `cu_` is tried as a Paid ID first.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

## CustomerAliases
<details><summary><code>client.customer_aliases.<a href="src/paid/customer_aliases/client.py">list</a>(...) -&gt; AsyncPager[CustomerAlias, CustomerAliasList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Lists the customer's aliases, newest first, including those for its units and those Paid made. Archived aliases are left out unless `includeArchived` is `true`. `customerUnit` limits the list to one unit's aliases (the root's include the whole customer's), and `source` to one label. `{customer}` takes the customer's `cus_` ID, your `externalId`, or one of its aliases. `{alias}` takes the alias's `als_` ID or its `value`, URL-encoded and matched ignoring letter case, within that customer; a value starting `als_` is tried as a Paid ID first.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.customer_aliases.list(
    customer="cus_Ac3mE9",
    customer_unit="qa",
    source="platform",
)
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**customer:** `str` — The customer's `cus_` ID, your `externalId`, or one of its aliases.
    
</dd>
</dl>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page. Omit it for the first page.
    
</dd>
</dl>

<dl>
<dd>

**customer_unit:** `typing.Optional[str]` — Only aliases for this unit of the customer: its `cu_` ID or your `externalId`.
    
</dd>
</dl>

<dl>
<dd>

**include_archived:** `typing.Optional[ListCustomerAliasesRequestIncludeArchived]` — Pass `true` to include archived objects.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**source:** `typing.Optional[str]` — Only aliases with this `source`, matched exactly.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.customer_aliases.<a href="src/paid/customer_aliases/client.py">create</a>(...) -&gt; AsyncHttpResponse[CustomerAlias]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Adds another of your IDs for the customer, or for one of its active units when `customerUnit` is set; usage sent under the `value` then lands on it, and the `value` names the customer anywhere the Date Versioned API accepts one. The `value` must be unique across the account, ignoring case, among aliases, customer external IDs and unit IDs (`resource_exists`). It can't contain `/`, `\`, `?`, `#`, `%` or a control character, start or end with a space, or start with `als_`. Signals already held under the value are released to the customer. `{customer}` takes the customer's `cus_` ID, your `externalId`, or one of its aliases. `{alias}` takes the alias's `als_` ID or its `value`, URL-encoded and matched ignoring letter case, within that customer; a value starting `als_` is tried as a Paid ID first.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.customer_aliases.create(
    customer="cus_Ac3mE9",
    value="ws_acme_prod",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**customer:** `str` — The customer's `cus_` ID, your `externalId`, or one of its aliases.
    
</dd>
</dl>

<dl>
<dd>

**value:** `str` — Your other ID for the customer, unique across your account ignoring letter case, among aliases, customer external IDs and unit IDs. Usage sent under it lands on the customer, or on `customerUnit`. Can't change. 1 to 255 characters, with no `/`, `\`, `?`, `#`, `%`, control character or space at either end, and not starting with `als_`.
    
</dd>
</dl>

<dl>
<dd>

**customer_unit:** `typing.Optional[str]` — An active unit of the customer for usage under the alias to land on: its `cu_` ID or your `externalId`. Leave it out, or send null, for the whole customer.
    
</dd>
</dl>

<dl>
<dd>

**metadata:** `typing.Optional[typing.Dict[str, str]]` — String key-value pairs of your own, up to 500 characters per value. Always updatable.
    
</dd>
</dl>

<dl>
<dd>

**source:** `typing.Optional[str]` — Your label for the system that sends under this alias, or null. Up to 64 characters. Defaults to null.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.customer_aliases.<a href="src/paid/customer_aliases/client.py">retrieve</a>(...) -&gt; AsyncHttpResponse[CustomerAlias]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Returns one alias, archived or not. `{customer}` takes the customer's `cus_` ID, your `externalId`, or one of its aliases. `{alias}` takes the alias's `als_` ID or its `value`, URL-encoded and matched ignoring letter case, within that customer; a value starting `als_` is tried as a Paid ID first.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.customer_aliases.retrieve(
    customer="cus_Ac3mE9",
    alias="ws_acme_prod",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**customer:** `str` — The customer's `cus_` ID, your `externalId`, or one of its aliases.
    
</dd>
</dl>

<dl>
<dd>

**alias:** `str` — The alias's `als_` ID or its `value`, URL-encoded and matched ignoring letter case, within that customer. A value starting `als_` is tried as a Paid ID first.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.customer_aliases.<a href="src/paid/customer_aliases/client.py">delete</a>(...) -&gt; AsyncHttpResponse[DeletedResource]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Permanently deletes an alias no usage was ever sent under, and frees its `value`. Paid checks the usage it recorded and the signals it holds at the moment of the call, so it doesn't wait for `used`, which can be behind: once usage has been sent under the alias it can't be deleted (`resource_in_use`), and `firstUsedAt` is recorded; archive it instead. An alias with `systemManaged: true` can't be changed (`alias_system_managed`). `{customer}` takes the customer's `cus_` ID, your `externalId`, or one of its aliases. `{alias}` takes the alias's `als_` ID or its `value`, URL-encoded and matched ignoring letter case, within that customer; a value starting `als_` is tried as a Paid ID first.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.customer_aliases.delete(
    customer="cus_Ac3mE9",
    alias="ws_acme_prod",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**customer:** `str` — The customer's `cus_` ID, your `externalId`, or one of its aliases.
    
</dd>
</dl>

<dl>
<dd>

**alias:** `str` — The alias's `als_` ID or its `value`, URL-encoded and matched ignoring letter case, within that customer. A value starting `als_` is tried as a Paid ID first.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.customer_aliases.<a href="src/paid/customer_aliases/client.py">update</a>(...) -&gt; AsyncHttpResponse[CustomerAlias]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Changes only the fields sent, `source` and `metadata`; `value`, `customer` and `customerUnit` never change. `metadata` replaces the whole map. An update that changes nothing returns the alias as it is. An alias with `systemManaged: true` can't be changed (`alias_system_managed`). `{customer}` takes the customer's `cus_` ID, your `externalId`, or one of its aliases. `{alias}` takes the alias's `als_` ID or its `value`, URL-encoded and matched ignoring letter case, within that customer; a value starting `als_` is tried as a Paid ID first.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.customer_aliases.update(
    customer="cus_Ac3mE9",
    alias="ws_acme_prod",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**customer:** `str` — The customer's `cus_` ID, your `externalId`, or one of its aliases.
    
</dd>
</dl>

<dl>
<dd>

**alias:** `str` — The alias's `als_` ID or its `value`, URL-encoded and matched ignoring letter case, within that customer. A value starting `als_` is tried as a Paid ID first.
    
</dd>
</dl>

<dl>
<dd>

**metadata:** `typing.Optional[typing.Dict[str, str]]` — Replaces the alias's whole metadata map; keys left out are removed.
    
</dd>
</dl>

<dl>
<dd>

**source:** `typing.Optional[str]` — Your label for the system that sends under this alias, or null. Up to 64 characters; null clears it.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.customer_aliases.<a href="src/paid/customer_aliases/client.py">archive</a>(...) -&gt; AsyncHttpResponse[CustomerAlias]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Labels the alias archived and leaves it out of the default list. Archiving doesn't stop the alias: it still names the customer, and usage sent under it still lands there, so usage sent late or backfilled is never lost. Use it for an alias you've stopped sending under; a used alias can't be deleted. Archiving an archived alias is `status_conflict`. An alias with `systemManaged: true` can't be changed (`alias_system_managed`). `{customer}` takes the customer's `cus_` ID, your `externalId`, or one of its aliases. `{alias}` takes the alias's `als_` ID or its `value`, URL-encoded and matched ignoring letter case, within that customer; a value starting `als_` is tried as a Paid ID first.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.customer_aliases.archive(
    customer="cus_Ac3mE9",
    alias="ws_acme_prod",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**customer:** `str` — The customer's `cus_` ID, your `externalId`, or one of its aliases.
    
</dd>
</dl>

<dl>
<dd>

**alias:** `str` — The alias's `als_` ID or its `value`, URL-encoded and matched ignoring letter case, within that customer. A value starting `als_` is tried as a Paid ID first.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.customer_aliases.<a href="src/paid/customer_aliases/client.py">unarchive</a>(...) -&gt; AsyncHttpResponse[CustomerAlias]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Removes the archived label, so the alias is in the default list again. Unarchiving an alias that isn't archived is `status_conflict`. An alias with `systemManaged: true` can't be changed (`alias_system_managed`). `{customer}` takes the customer's `cus_` ID, your `externalId`, or one of its aliases. `{alias}` takes the alias's `als_` ID or its `value`, URL-encoded and matched ignoring letter case, within that customer; a value starting `als_` is tried as a Paid ID first.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.customer_aliases.unarchive(
    customer="cus_Ac3mE9",
    alias="ws_acme_prod",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**customer:** `str` — The customer's `cus_` ID, your `externalId`, or one of its aliases.
    
</dd>
</dl>

<dl>
<dd>

**alias:** `str` — The alias's `als_` ID or its `value`, URL-encoded and matched ignoring letter case, within that customer. A value starting `als_` is tried as a Paid ID first.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

## contacts
<details><summary><code>client.contacts.<a href="src/paid/contacts/client.py">list</a>(...) -&gt; AsyncPager[Contact, ContactList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Lists contacts, newest first. Filter by `customer`, `roles` or `email`; archived contacts are left out unless `includeArchived=true`.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.contacts.list()
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page. Omit it for the first page.
    
</dd>
</dl>

<dl>
<dd>

**customer:** `typing.Optional[str]` — Only this customer's contacts, by `cus_` ID, `externalId` or alias.
    
</dd>
</dl>

<dl>
<dd>

**email:** `typing.Optional[str]` — Only contacts with this email, ignoring case.
    
</dd>
</dl>

<dl>
<dd>

**include_archived:** `typing.Optional[ListContactsRequestIncludeArchived]` — Pass `true` to include archived objects.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**roles:** `typing.Optional[
    typing.Union[
        ListContactsRequestRolesItem,
        typing.Sequence[ListContactsRequestRolesItem],
    ]
]` — Only contacts with any of these roles. Repeat the parameter for more than one: `roles=billing&roles=accountsPayable`.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.contacts.<a href="src/paid/contacts/client.py">create</a>(...) -&gt; AsyncHttpResponse[Contact]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Adds a person who receives a customer's invoices or billing alerts. `customer` takes the `cus_` ID, your `externalId` or an alias; an archived customer is refused with `resource_archived`. An `externalId` already held by another contact, archived ones included, returns 409 `resource_exists`.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.contacts.create(
    customer="cus_8HqL2xT",
    email="ap@northwind.example",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**customer:** `str` — The customer the contact belongs to. Requests take the `cus_` ID, your `externalId` or an alias; responses return the `cus_` ID.
    
</dd>
</dl>

<dl>
<dd>

**email:** `str` — Where Paid sends invoices and alerts for this contact.
    
</dd>
</dl>

<dl>
<dd>

**address:** `typing.Optional[AddressInput]` 
    
</dd>
</dl>

<dl>
<dd>

**external_id:** `typing.Optional[str]` — Your ID for the contact, 1 to 255 characters, e.g. a CRM contact ID. Unique among contacts on your account, ignoring letter case.
    
</dd>
</dl>

<dl>
<dd>

**first_name:** `typing.Optional[str]` — First name, used to greet the contact in emails.
    
</dd>
</dl>

<dl>
<dd>

**last_name:** `typing.Optional[str]` — Last name.
    
</dd>
</dl>

<dl>
<dd>

**metadata:** `typing.Optional[typing.Dict[str, str]]` — String key-value pairs of your own, up to 500 characters per value. Always updatable.
    
</dd>
</dl>

<dl>
<dd>

**phone:** `typing.Optional[str]` — Phone number.
    
</dd>
</dl>

<dl>
<dd>

**roles:** `typing.Optional[typing.Sequence[CreateContactRequestRolesItem]]` — What the contact handles. Empty when the contact receives only what an order or invoice names it for. Defaults to empty.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.contacts.<a href="src/paid/contacts/client.py">retrieve</a>(...) -&gt; AsyncHttpResponse[Contact]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Retrieves a contact. `{contact}` takes the contact's `con_` ID or your `externalId`. A value starting `con_` is tried as a Paid ID first.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.contacts.retrieve(
    contact="con_4Ld8Qe",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**contact:** `str` — The contact's `con_` ID or your `externalId`.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.contacts.<a href="src/paid/contacts/client.py">update</a>(...) -&gt; AsyncHttpResponse[Contact]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Changes only the fields sent. `customer` can change only while no order or invoice names the contact (400 `resource_in_use`). An archived contact can't be changed (400 `resource_archived`). `{contact}` takes the contact's `con_` ID or your `externalId`. A value starting `con_` is tried as a Paid ID first.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.contacts.update(
    contact="con_4Ld8Qe",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**contact:** `str` — The contact's `con_` ID or your `externalId`.
    
</dd>
</dl>

<dl>
<dd>

**address:** `typing.Optional[AddressInput]` 
    
</dd>
</dl>

<dl>
<dd>

**customer:** `typing.Optional[str]` — Move the contact to another customer. Only while no order or invoice names it (`resource_in_use` otherwise).
    
</dd>
</dl>

<dl>
<dd>

**email:** `typing.Optional[str]` — Where Paid sends invoices and alerts for this contact.
    
</dd>
</dl>

<dl>
<dd>

**external_id:** `typing.Optional[str]` — A new ID of your own for the contact, or null to clear it.
    
</dd>
</dl>

<dl>
<dd>

**first_name:** `typing.Optional[str]` — First name, used to greet the contact in emails.
    
</dd>
</dl>

<dl>
<dd>

**last_name:** `typing.Optional[str]` — Last name.
    
</dd>
</dl>

<dl>
<dd>

**metadata:** `typing.Optional[typing.Dict[str, str]]` — Replaces the contact's metadata.
    
</dd>
</dl>

<dl>
<dd>

**phone:** `typing.Optional[str]` — Phone number.
    
</dd>
</dl>

<dl>
<dd>

**roles:** `typing.Optional[typing.Sequence[UpdateContactRequestRolesItem]]` — Replaces the contact's roles; `[]` removes them all.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.contacts.<a href="src/paid/contacts/client.py">archive</a>(...) -&gt; AsyncHttpResponse[Contact]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Archives a contact. It stays on the orders and invoices that name it but receives nothing more, and can't be added to new ones (`resource_archived`). An order or invoice whose named contacts are all archived sends to its customer's default recipients instead. Archiving an archived contact returns it unchanged. `{contact}` takes the contact's `con_` ID or your `externalId`. A value starting `con_` is tried as a Paid ID first.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.contacts.archive(
    contact="con_4Ld8Qe",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**contact:** `str` — The contact's `con_` ID or your `externalId`.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

## invoices
<details><summary><code>client.invoices.<a href="src/paid/invoices/client.py">list</a>(...) -&gt; AsyncPager[Invoice, InvoiceList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Lists invoices, newest first.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.invoices.list(
    currency="usd",
    customer="cus_W4bT3c",
)
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**adjustment:** `typing.Optional[str]` — Only invoices with a line carrying this `adj_` adjustment's money, drafts included. Requires `Paid-Beta: adjustments=v1`.
    
</dd>
</dl>

<dl>
<dd>

**currency:** `typing.Optional[str]` — Lowercase ISO 4217 currency code, e.g. `usd`. Must be enabled on your account.
    
</dd>
</dl>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page. Omit it for the first page.
    
</dd>
</dl>

<dl>
<dd>

**customer:** `typing.Optional[str]` — Only this customer's invoices: its `cus_` ID, your `externalId`, or one of its aliases.
    
</dd>
</dl>

<dl>
<dd>

**due_at_gte:** `typing.Optional[dt.datetime]` — Due at or after this time.
    
</dd>
</dl>

<dl>
<dd>

**due_at_lt:** `typing.Optional[dt.datetime]` — Due before this time.
    
</dd>
</dl>

<dl>
<dd>

**issued_at_gte:** `typing.Optional[dt.datetime]` — Issued at or after this time.
    
</dd>
</dl>

<dl>
<dd>

**issued_at_lt:** `typing.Optional[dt.datetime]` — Issued before this time.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**number:** `typing.Optional[str]` — The invoice with this number.
    
</dd>
</dl>

<dl>
<dd>

**order:** `typing.Optional[str]` — Only this `ord_` order's invoices.
    
</dd>
</dl>

<dl>
<dd>

**overdue:** `typing.Optional[ListInvoicesRequestOverdue]` — `true` for overdue invoices only, `false` to omit them.
    
</dd>
</dl>

<dl>
<dd>

**payment_status:** `typing.Optional[ListInvoicesRequestPaymentStatus]` — `paid` once nothing is owed, by payments or credit notes. `partiallyPaid` only once a payment was received: credit notes alone leave it `unpaid`, and show in `amounts.credited`. Expect new values.
    
</dd>
</dl>

<dl>
<dd>

**purchase_order_number:** `typing.Optional[str]` — Invoices with this purchase order number.
    
</dd>
</dl>

<dl>
<dd>

**source:** `typing.Optional[ListInvoicesRequestSource]` — `order` when the billing run, an activation or an amendment built it from an order, `manual` when it was created with `invoices.create`.
    
</dd>
</dl>

<dl>
<dd>

**status:** `typing.Optional[ListInvoicesRequestStatus]` — `building` while a billing run adds its lines, then `draft` until finalized, then `finalized`. `uncollectible` once written off, `voided` once voided; `voided` is final. A `building` invoice can't be changed. Payment is `paymentStatus`, not this. Expect new values.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.invoices.<a href="src/paid/invoices/client.py">create</a>(...) -&gt; AsyncHttpResponse[Invoice]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Creates a manual invoice as a `draft`, for a charge outside any order. Order invoices come from their order and can't be created.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import ManualInvoiceLineInput, Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.invoices.create(
    currency="usd",
    customer="cus_W4bT3c",
    lines=[
        ManualInvoiceLineInput(
            description="Onboarding workshop (2 days)",
            quantity="2",
            unit_amount="225000",
        )
    ],
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**currency:** `str` — The currency the invoice bills in, as a lowercase ISO 4217 code, e.g. `usd`. Must be one of the account's active currencies.
    
</dd>
</dl>

<dl>
<dd>

**customer:** `str` — The customer to bill: its `cus_` ID, your `externalId`, or one of its aliases.
    
</dd>
</dl>

<dl>
<dd>

**lines:** `typing.Sequence[ManualInvoiceLineInput]` — The lines, 1 to 250.
    
</dd>
</dl>

<dl>
<dd>

**billing_contacts:** `typing.Optional[typing.Sequence[str]]` — `con_` contacts of the customer who receive it. Defaults to the customer's billing contacts. Another customer's contact is `customer_mismatch` and an archived one `resource_archived`, both with `param: billingContacts[i]`.
    
</dd>
</dl>

<dl>
<dd>

**due_at:** `typing.Optional[dt.datetime]` — When payment is due, overriding `paymentTerms`. Must be on or after now.
    
</dd>
</dl>

<dl>
<dd>

**metadata:** `typing.Optional[typing.Dict[str, str]]` — String key-value pairs of your own, up to 500 characters per value. Always updatable.
    
</dd>
</dl>

<dl>
<dd>

**payment_terms:** `typing.Optional[CreateInvoiceRequestPaymentTerms]` — Defaults to `net30`.
    
</dd>
</dl>

<dl>
<dd>

**purchase_order_number:** `typing.Optional[str]` — Printed on the document.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.invoices.<a href="src/paid/invoices/client.py">search</a>(...) -&gt; AsyncPager[Invoice, InvoiceList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Finds invoices by conditions on their fields, including the billed customer's current `name` and `email`, a comparison on `amounts.total` or `amounts.remaining`, and `or` groups, and returns them as the list does: a page, newest first. Every entry of `filters` must hold. A customer-scoped key finds only its own customer's invoices, whatever the filters say. A read, sent as a POST because the conditions are a structured body: it creates nothing and is safe to retry. Use `invoices.list` when a list filter is all you need.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid, SearchInvoicesCondition, SearchInvoicesGroup

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.invoices.search(
    filters=[
        SearchInvoicesCondition(
            field="status",
            op="eq",
            values=["finalized"],
        ),
        SearchInvoicesCondition(
            field="amounts.total",
            op="gte",
            values=["100000"],
        ),
        SearchInvoicesGroup(
            or_=[
                SearchInvoicesCondition(
                    field="customer.name",
                    op="contains",
                    values=["northwind"],
                ),
                SearchInvoicesCondition(
                    field="customer.email",
                    op="contains",
                    values=["northwind"],
                ),
            ],
        ),
    ],
    limit=20,
)
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page, sent with the same `filters`. Leave it out, or send null, for the first page.
    
</dd>
</dl>

<dl>
<dd>

**filters:** `typing.Optional[typing.Sequence[SearchInvoicesRequestFiltersItem]]` — Up to 20 entries, every one of which must hold: a condition `{ field, op, values }`, or a group `{ "or": [conditions] }` that holds when at least one of its conditions does. Leave it out, or send `[]`, to match every object, as the list does.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.invoices.<a href="src/paid/invoices/client.py">preview</a>(...) -&gt; AsyncHttpResponse[InvoicePreview]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Returns what the order's next invoice would be right now, with its lines inline. Nothing is stored. The order must be active or paused. Rate card fees are previewed when rate card billing is enabled for the seller account. A rate card fee priced in a credit currency is billed only as money overage for usage past the customer's credit grants, so its preview shows only that overage line, or no line when the grants cover the usage; credit balances are not invoice lines. Money calculation, usageLine, asOf and usageNotIncluded fields also require the seller org’s completed usage line identity backfill in addition to Paid-Beta: invoices=v1 and enrollment; they are omitted until then.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.invoices.preview(
    order="ord_5Kp2Wz",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**order:** `str` — The `ord_` order whose next invoice to preview.
    
</dd>
</dl>

<dl>
<dd>

**expand:** `typing.Optional[
    typing.Union[
        PreviewInvoicesRequestExpandItem,
        typing.Sequence[PreviewInvoicesRequestExpandItem],
    ]
]` — References to return as full objects instead of IDs. Repeat it for several, up to 4. A reference that cannot be read with this key stays an ID.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.invoices.<a href="src/paid/invoices/client.py">preview_from_usage</a>(...) -&gt; AsyncHttpResponse[InvoicePreviewList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Prices the usage you send on a draft order, with the draft's negotiated pricing, and returns every invoice the order would issue from its activation until its first billing period's usage is billed, in issue order. They are the invoices billing would build if the order were activated and the same usage recorded: a fee billed in advance is on the invoice issued when it starts, and usage is on the one issued when its period closes, beside any fee due that day. Usage lines carry the same rate card details and discount rows as an issued invoice's. Nothing is stored and no usage is recorded: a read sent as a POST, safe to retry. The order must be a draft; for an active or paused order, `invoices.preview` previews the next invoice from recorded usage. A reading on a rate card priced in credits is refused.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
import datetime

from paid import InvoicePreviewUsage, Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.invoices.preview_from_usage(
    order="ord_5Kp2Wz",
    usage=[
        InvoicePreviewUsage(
            at=datetime.datetime.fromisoformat(
                "2024-01-15 09:30:00+00:00",
            ),
            quantity="1200000",
            rate="lite",
            rate_card="search",
        )
    ],
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**order:** `str` — The `ord_` draft order whose first invoices to preview.
    
</dd>
</dl>

<dl>
<dd>

**usage:** `typing.Sequence[InvoicePreviewUsage]` — The usage to price, 1 to 1000 readings. Nothing is recorded.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.invoices.<a href="src/paid/invoices/client.py">list_lineages</a>(...) -&gt; AsyncPager[InvoiceLineageLine, InvoiceLineageList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Lists invoice lines across issued and draft invoices, oldest first, each the invoice line `GET /v1/invoices/{invoice}/lines` returns with its `invoice`, `customer` and `order`. Each line says what it is made of: `calculation` how it was priced, `usageLine` the usage it bills, and `adjusts` when it is late or voided usage for an earlier, already invoiced period. Filter by `invoice`, `customer` or `order` (one is required), and by the days a line pays for: `startsAt` and `endsAt`, midnights in the account's billing timezone (else 400 `misaligned_range`), select lines whose `servicePeriod.startsAt` is in the window, and are required unless `invoice` is set. A 403 `beta_not_enabled` means the account's usage line identities or service days are still being backfilled.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.invoices.list_lineages(
    customer="cus_W4bT3c",
)
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page. Omit it for the first page.
    
</dd>
</dl>

<dl>
<dd>

**customer:** `typing.Optional[str]` — Only lines on this customer's invoices. One of `invoice`, `customer` or `order` is required: its `cus_` ID, your `externalId`, or one of its aliases.
    
</dd>
</dl>

<dl>
<dd>

**ends_at:** `typing.Optional[dt.datetime]` — End of the window, exclusive: a midnight in the account's billing timezone, after `startsAt`.
    
</dd>
</dl>

<dl>
<dd>

**invoice:** `typing.Optional[str]` — Only this `inv_` invoice's lines. One of `invoice`, `customer` or `order` is required.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**order:** `typing.Optional[str]` — Only lines this `ord_` order produced. With `customer`, the order must be the customer's.
    
</dd>
</dl>

<dl>
<dd>

**starts_at:** `typing.Optional[dt.datetime]` — Start of the window, inclusive: a midnight in the account's billing timezone. A line is in the window when its `servicePeriod.startsAt` is in [`startsAt`, `endsAt`); a line whose days aren't recorded is in no window. Required, with `endsAt`, unless `invoice` is set.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.invoices.<a href="src/paid/invoices/client.py">retrieve</a>(...) -&gt; AsyncHttpResponse[Invoice]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Returns one invoice. `{invoice}` takes the invoice's `inv_` ID.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.invoices.retrieve(
    invoice="invoice",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**invoice:** `str` — The invoice's `inv_` ID.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.invoices.<a href="src/paid/invoices/client.py">update</a>(...) -&gt; AsyncHttpResponse[Invoice]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Changes `metadata` and `billingContacts` in any status; `dueAt` and `purchaseOrderNumber` on drafts; `paymentTerms` and `lines` on manual drafts. Order drafts' lines change only through `regenerate`. `{invoice}` takes the invoice's `inv_` ID.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.invoices.update(
    invoice="invoice",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**invoice:** `str` — The invoice's `inv_` ID.
    
</dd>
</dl>

<dl>
<dd>

**billing_contacts:** `typing.Optional[typing.Sequence[str]]` — Any status. Replaces the list; `[]` clears it. An archived contact the invoice already names may stay, but can't be added (`resource_archived`).
    
</dd>
</dl>

<dl>
<dd>

**due_at:** `typing.Optional[dt.datetime]` — Drafts only.
    
</dd>
</dl>

<dl>
<dd>

**lines:** `typing.Optional[typing.Sequence[ManualInvoiceLineInput]]` — Manual drafts only: the full new list. Order drafts are rebuilt with `regenerate`.
    
</dd>
</dl>

<dl>
<dd>

**metadata:** `typing.Optional[typing.Dict[str, str]]` — String key-value pairs of your own, up to 500 characters per value. Always updatable.
    
</dd>
</dl>

<dl>
<dd>

**payment_terms:** `typing.Optional[UpdateInvoiceRequestPaymentTerms]` — Manual drafts only.
    
</dd>
</dl>

<dl>
<dd>

**purchase_order_number:** `typing.Optional[str]` — Drafts only. `null` clears it.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.invoices.<a href="src/paid/invoices/client.py">list_lines</a>(...) -&gt; AsyncPager[InvoiceLine, InvoiceLineList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Lists an invoice's lines in the order it prints them. Calculation and usageLine fields and the usageLine filter also require the seller org’s completed usage line identity backfill in addition to Paid-Beta: invoices=v1 and enrollment. Until then, the fields are omitted and the usageLine filter returns 400 invalid_request. When rate card details are enabled for the account, those lines show the rate, version, unit price and discounts recorded when they were billed. `{invoice}` takes the invoice's `inv_` ID.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.invoices.list_lines(
    invoice="invoice",
)
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**invoice:** `str` — The invoice's `inv_` ID.
    
</dd>
</dl>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page. Omit it for the first page.
    
</dd>
</dl>

<dl>
<dd>

**expand:** `typing.Optional[
    typing.Union[
        ListLinesInvoicesRequestExpandItem,
        typing.Sequence[ListLinesInvoicesRequestExpandItem],
    ]
]` — References to return as full objects instead of IDs. Repeat it for several, up to 4. A reference that cannot be read with this key stays an ID.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**usage_line:** `typing.Optional[str]` — Only charges billing this stored usage line. Requires Paid-Beta: invoices=v1, enrollment and the seller org’s completed usage line identity backfill; until then this filter returns 400 invalid_request.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.invoices.<a href="src/paid/invoices/client.py">finalize</a>(...) -&gt; AsyncHttpResponse[Invoice]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Issues a draft: assigns its legal `number`, stamps `issuedAt`, re-stamps `dueAt` and commits tax. Irreversible. If the customer has a default card and the account charges through Paid, the card is charged. `{invoice}` takes the invoice's `inv_` ID.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.invoices.finalize(
    invoice="invoice",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**invoice:** `str` — The invoice's `inv_` ID.
    
</dd>
</dl>

<dl>
<dd>

**send:** `typing.Optional[bool]` — Email it to `billingContacts` once finalized. Omit it to follow the order's `invoiceSettings.autoSend` (`false` for manual invoices).
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.invoices.<a href="src/paid/invoices/client.py">send</a>(...) -&gt; AsyncHttpResponse[Invoice]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Emails a finalized invoice to `to` when given, otherwise to its active `billingContacts`, or the customer's billing contacts when it names none, and sets `sentAt`. With no one to send to, it's 400 `no_recipients`. Can be repeated. `{invoice}` takes the invoice's `inv_` ID.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.invoices.send(
    invoice="invoice",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**invoice:** `str` — The invoice's `inv_` ID.
    
</dd>
</dl>

<dl>
<dd>

**to:** `typing.Optional[typing.Sequence[str]]` — Up to 10 addresses to send it to instead of `billingContacts`.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.invoices.<a href="src/paid/invoices/client.py">pay</a>(...) -&gt; AsyncHttpResponse[Invoice]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Charges what a finalized or uncollectible invoice still owes to a saved card through the account's payment processor. Returns the invoice once the charge succeeds or while it's processing; a declined charge or one needing the buyer's 3-D Secure step is a 402. `{invoice}` takes the invoice's `inv_` ID.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.invoices.pay(
    invoice="invoice",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**invoice:** `str` — The invoice's `inv_` ID.
    
</dd>
</dl>

<dl>
<dd>

**payment_method:** `typing.Optional[str]` — The `pm_` card to charge. It must belong to the customer the invoice charges. Defaults to that customer's default payment method.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.invoices.<a href="src/paid/invoices/client.py">void</a>(...) -&gt; AsyncHttpResponse[Invoice]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Voids an invoice and undoes what it caused: the order's billing rewinds so the next run rebuilds the period. Final. Refused once anything was paid: issue a credit note instead. `{invoice}` takes the invoice's `inv_` ID.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.invoices.void(
    invoice="invoice",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**invoice:** `str` — The invoice's `inv_` ID.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.invoices.<a href="src/paid/invoices/client.py">mark_uncollectible</a>(...) -&gt; AsyncHttpResponse[Invoice]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Writes off a finalized invoice that still owes something: it stops counting as overdue and dunning stops. A payment recorded later still applies. `{invoice}` takes the invoice's `inv_` ID.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.invoices.mark_uncollectible(
    invoice="invoice",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**invoice:** `str` — The invoice's `inv_` ID.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.invoices.<a href="src/paid/invoices/client.py">regenerate</a>(...) -&gt; AsyncHttpResponse[Invoice]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Rebuilds an order draft's lines from the order as it is now and recalculates tax, keeping the `inv_` ID. `{invoice}` takes the invoice's `inv_` ID.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.invoices.regenerate(
    invoice="invoice",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**invoice:** `str` — The invoice's `inv_` ID.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

## orders
<details><summary><code>client.orders.<a href="src/paid/orders/client.py">list</a>(...) -&gt; AsyncPager[Order, OrderList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Lists orders newest first, each with all its lines, ended ones included. Filter by `customer`, `status`, `externalId`, `startsAt[gte]` or `endsAt[lt]`. Ended orders are included unless `includeEnded` is `false`.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.orders.list()
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page. Omit it for the first page.
    
</dd>
</dl>

<dl>
<dd>

**customer:** `typing.Optional[str]` — A Paid ID, external ID or resource key, as supported by the referenced resource.
    
</dd>
</dl>

<dl>
<dd>

**ends_at_lt:** `typing.Optional[dt.datetime]` — Exclusive end filter.
    
</dd>
</dl>

<dl>
<dd>

**external_id:** `typing.Optional[str]` — Your stable identifier, 1 to 255 characters.
    
</dd>
</dl>

<dl>
<dd>

**include_ended:** `typing.Optional[ListOrdersRequestIncludeEnded]` — Include ended orders; defaults to true.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**starts_at_gte:** `typing.Optional[dt.datetime]` — Inclusive start filter.
    
</dd>
</dl>

<dl>
<dd>

**status:** `typing.Optional[ListOrdersRequestStatus]` — Order lifecycle state.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.orders.<a href="src/paid/orders/client.py">create</a>(...) -&gt; AsyncHttpResponse[Order]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Creates a draft order and attaches the version in effect at each line's start. An `invoiceSettings` setting left out takes the account's; `includeVirtualBankAccount` needs virtual bank accounts enabled for the account (403 `feature_not_enabled` otherwise, 500 `api_error` when Paid can't check), and the order returned shows it only when they are. The order is returned as a `draft`, with `activatedAt` null, and bills nothing until `activate` is called. The customer who pays (the customer's `parent`, else the customer) needs a complete billing address, which its `addressComplete` tells; without one the order is refused with `billing_address_missing`. Send an Idempotency-Key to create the order and retry if billing cannot confirm the result.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
import datetime

from paid import CreateRateCardOrderPriceLinePrice, Paid
from paid.orders import CreateRateCardOrderRequestLinesItem_Price

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.orders.create(
    currency="usd",
    customer="customer",
    lines=[
        CreateRateCardOrderRequestLinesItem_Price(
            price=CreateRateCardOrderPriceLinePrice(
                price="price",
            ),
        )
    ],
    starts_at=datetime.datetime.fromisoformat(
        "2024-01-15 09:30:00+00:00",
    ),
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**currency:** `str` — Required. The currency the order bills in, as a lowercase ISO 4217 code, e.g. `usd`. Must be one of the account's active currencies; an order keeps its currency if the currency is made inactive later.
    
</dd>
</dl>

<dl>
<dd>

**customer:** `str` — A Paid ID, external ID or resource key, as supported by the referenced resource.
    
</dd>
</dl>

<dl>
<dd>

**lines:** `typing.Sequence[CreateRateCardOrderRequestLinesItem]` — The rate card lines assigned before activation, and any recurring price lines, such as a flat platform fee or a price that grants credits. At least one rate card line is required, and a price can appear once.
    
</dd>
</dl>

<dl>
<dd>

**starts_at:** `dt.datetime` — When billing starts.
    
</dd>
</dl>

<dl>
<dd>

**billing_contacts:** `typing.Optional[typing.Sequence[str]]` — Up to 100 `con_` contacts of the customer who pays (the customer's `parent`, else the customer), who receive the order's invoice emails. Left out or `[]`, the order lists none and its emails go to the customer's billing and accounts payable contacts. Another customer's contact is `customer_mismatch` and an archived one `resource_archived`, both with `param: billingContacts[i]`.
    
</dd>
</dl>

<dl>
<dd>

**billing_cycle:** `typing.Optional[CreateRateCardOrderRequestBillingCycle]` — When the order invoices: every calendar month, on `anchorDay`, or on the day it starts when `anchorDay` is left out.
    
</dd>
</dl>

<dl>
<dd>

**ends_at:** `typing.Optional[dt.datetime]` — Exclusive end; null means no end.
    
</dd>
</dl>

<dl>
<dd>

**external_id:** `typing.Optional[str]` — Your stable identifier, 1 to 255 characters.
    
</dd>
</dl>

<dl>
<dd>

**invoice_settings:** `typing.Optional[OrderInvoiceSettings]` 
    
</dd>
</dl>

<dl>
<dd>

**metadata:** `typing.Optional[typing.Dict[str, str]]` — String key-value pairs of your own, up to 500 characters per value. Always updatable.
    
</dd>
</dl>

<dl>
<dd>

**name:** `typing.Optional[str]` — The resource name.
    
</dd>
</dl>

<dl>
<dd>

**negotiated_pricing:** `typing.Optional[typing.Sequence[NegotiatedPricingEntryInput]]` — Changes to the list price for this deal: contracted prices, discounts and surcharges. They belong to the order: deleting a draft order deletes them, and on a running order only an amendment adds or ends entries. Defaults to none.
    
</dd>
</dl>

<dl>
<dd>

**payment_terms:** `typing.Optional[CreateRateCardOrderRequestPaymentTerms]` — Invoice payment terms.
    
</dd>
</dl>

<dl>
<dd>

**purchase_order_number:** `typing.Optional[str]` — Purchase-order number printed on invoices.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.orders.<a href="src/paid/orders/client.py">search</a>(...) -&gt; AsyncPager[Order, OrderList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Finds orders by conditions on their fields, such as `status`, part of the customer's name or email, a date range or a metadata value, with `or` groups, and returns them as the list does: a page, newest first, each with all its lines. Every entry of `filters` must hold. A read, sent as a POST because the conditions are a structured body: it creates nothing and is safe to retry. Use `orders.list` when a list filter is all you need.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid, SearchOrdersCondition, SearchOrdersGroup

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.orders.search(
    filters=[
        SearchOrdersCondition(
            field="status",
            op="eq",
            values=["active"],
        ),
        SearchOrdersCondition(
            field="currency",
            op="eq",
            values=["usd"],
        ),
        SearchOrdersGroup(
            or_=[
                SearchOrdersCondition(
                    field="customer.name",
                    op="contains",
                    values=["northwind"],
                ),
                SearchOrdersCondition(
                    field="customer.email",
                    op="contains",
                    values=["northwind"],
                ),
            ],
        ),
    ],
    limit=20,
)
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page, sent with the same `filters`. Leave it out, or send null, for the first page.
    
</dd>
</dl>

<dl>
<dd>

**filters:** `typing.Optional[typing.Sequence[SearchOrdersRequestFiltersItem]]` — Up to 20 entries, every one of which must hold: a condition `{ field, op, values }`, or a group `{ "or": [conditions] }` that holds when at least one of its conditions does. Leave it out, or send `[]`, to match every object, as the list does.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.orders.<a href="src/paid/orders/client.py">retrieve</a>(...) -&gt; AsyncHttpResponse[Order]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Returns one order in any status, with all its lines, ended ones included. `{order}` takes the order's `ord_` ID.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.orders.retrieve(
    order="order",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**order:** `str` — A Paid ID, external ID or resource key, as supported by the referenced resource.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.orders.<a href="src/paid/orders/client.py">delete</a>(...) -&gt; AsyncHttpResponse[DeletedResource]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Permanently deletes a draft order and its lines, with or without a rate card line. A rate card line's link to its card's version is removed; the rate card and its versions are kept. Deleting an order that isn't a `draft` is `status_conflict`, and a draft that an invoice of any status names, or an invoice line names through one of its lines, is `resource_in_use`, so an invoice never loses its order. So is a draft with a rate card line whose version changes after its first, which a failed delete couldn't restore. A rate card draft on an account without rate cards is `invalid_request`. When billing doesn't confirm it released the draft's credits and rate card lines, nothing is deleted and the answer is `billing_unavailable`; retry the delete. While another change to the order is in progress it is `order_locked`. `{order}` takes the order's `ord_` ID.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.orders.delete(
    order="order",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**order:** `str` — A Paid ID, external ID or resource key, as supported by the referenced resource.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.orders.<a href="src/paid/orders/client.py">update</a>(...) -&gt; AsyncHttpResponse[Order]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Changes an order's `name`, `externalId`, `metadata`, `purchaseOrderNumber`, `paymentTerms`, `billTo`, `billingContacts` or `invoiceSettings`, in any status; a field left out keeps its value, and `null` clears a nullable one; for `invoiceSettings.autoFinalize` and `autoSend` it follows the account's setting again, and `invoiceSettings.includePaymentInstructions`, `includePaymentLink` and `includeVirtualBankAccount` take no `null`; `includeVirtualBankAccount` needs virtual bank accounts enabled for the account (403 `feature_not_enabled` otherwise, 500 `api_error` when Paid can't check, before anything is written), and an order shows it only when they are. `metadata` and `billingContacts` replace the whole map or list. Any other field is `invalid_request` naming it: change lines, dates, currency or the billing cycle with an amendment; for a fee priced by a rate card, delete and recreate a draft order, or move an active order to another version with a migration. An `externalId` another order of the account holds for overlapping dates is `resource_exists`. An update that changes nothing writes nothing. While another change to the order is in progress it is `order_locked`, retried with the same Idempotency-Key. Returns the order. `{order}` takes the order's `ord_` ID.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.orders.update(
    order="order",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**order:** `str` — A Paid ID, external ID or resource key, as supported by the referenced resource.
    
</dd>
</dl>

<dl>
<dd>

**billing_contacts:** `typing.Optional[typing.Sequence[str]]` — Replaces the list, up to 100: `con_` contacts of the customer who pays, who receive its invoice emails from now on, including later emails about invoices already made; `[]` removes them all. Another customer's contact is `customer_mismatch` and an archived one not already listed `resource_archived`, both with `param: billingContacts[i]`.
    
</dd>
</dl>

<dl>
<dd>

**bill_to:** `typing.Optional[str]` — The customer who pays for invoices issued from now on; null bills the order's customer.
    
</dd>
</dl>

<dl>
<dd>

**external_id:** `typing.Optional[str]` — Your stable identifier, 1 to 255 characters; null removes it. One another order of the account holds for overlapping dates is `resource_exists`.
    
</dd>
</dl>

<dl>
<dd>

**invoice_settings:** `typing.Optional[UpdateOrderInvoiceSettings]` 
    
</dd>
</dl>

<dl>
<dd>

**metadata:** `typing.Optional[typing.Dict[str, str]]` — Replaces the whole map; `{}` removes every key. Values up to 500 characters.
    
</dd>
</dl>

<dl>
<dd>

**name:** `typing.Optional[str]` — The resource name.
    
</dd>
</dl>

<dl>
<dd>

**payment_terms:** `typing.Optional[UpdateOrderRequestPaymentTerms]` — Payment terms of invoices issued from now on. An order that stores none bills on net30.
    
</dd>
</dl>

<dl>
<dd>

**purchase_order_number:** `typing.Optional[str]` — Purchase-order number printed on invoices issued from now on; null removes it.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.orders.<a href="src/paid/orders/client.py">pause</a>(...) -&gt; AsyncHttpResponse[Order]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Stops invoicing an active order without ending it. Usage is still recorded while it is paused. Pausing an order that isn't `active` is `status_conflict`; pausing one with a fee priced by a rate card is `beta_not_enabled` unless the account is in the `rate_cards` beta; while another change to it is in progress it is `order_locked`, retried with the same Idempotency-Key. Returns the order, now `paused`; if it is paused but can't be read back, it is `order_read_back_failed`, which the same key replays: retrieve the order rather than retry. If billing's answer doesn't arrive (it times out, or the connection fails after the request may have been sent), it is `order_change_unconfirmed`, also replayed: retrieve the order to see whether the change was made, and use a new key to try again. `{order}` takes the order's `ord_` ID.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.orders.pause(
    order="order",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**order:** `str` — A Paid ID, external ID or resource key, as supported by the referenced resource.
    
</dd>
</dl>

<dl>
<dd>

**reason:** `typing.Optional[str]` — Why invoicing is paused, recorded with the pause and in the audit log. Up to 500 characters. When none is sent, `Paused through the API` is recorded.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.orders.<a href="src/paid/orders/client.py">resume</a>(...) -&gt; AsyncHttpResponse[Order]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Restarts invoicing a paused order, including one still `activating`. Resuming an order whose invoicing isn't paused is `status_conflict`; while another change to it is in progress it is `order_locked`, retried with the same Idempotency-Key. Returns the order as it now stands; if it is resumed but can't be read back, it is `order_read_back_failed`, which the same key replays: retrieve the order rather than retry. If billing's answer doesn't arrive (it times out, or the connection fails after the request may have been sent), it is `order_change_unconfirmed`, also replayed: retrieve the order to see whether the change was made, and use a new key to try again. `{order}` takes the order's `ord_` ID.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.orders.resume(
    order="order",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**order:** `str` — A Paid ID, external ID or resource key, as supported by the referenced resource.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.orders.<a href="src/paid/orders/client.py">activate</a>(...) -&gt; AsyncHttpResponse[Order]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Starts billing a draft order. Returns `200` with the order `active`, or `202` with it `activating` while billing finishes setting up a rate card order. A rate card order billing set up but whose credits due at activation it hasn't confirmed (a `503` `rate_card_order_unconfirmed`) gets them when activate is retried. Activating any other order that isn't a `draft` is `status_conflict`; while another change to it is in progress it is `order_locked`, retried with the same Idempotency-Key. A churned, archived or missing customer, or an order with no lines, is `invalid_request`; a `draft` customer's order can be activated. An order whose payer (`billTo`, else its customer) has no complete billing address is `billing_address_missing`. When billing refuses, the order stays a draft and the refusal is returned. If billing can't be reached, the order stays a draft and it is `billing_unavailable`, retried with the same key. If billing fails, or its answer doesn't arrive, while setting up an order without rate card lines, the order stays `active` and it is `order_change_unconfirmed`, which the same key replays: retrieve the order rather than activate it again. Gated with create, by `rate_cards=v1`. `{order}` takes the order's `ord_` ID.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.orders.activate(
    order="order",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**order:** `str` — A Paid ID, external ID or resource key, as supported by the referenced resource.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.orders.<a href="src/paid/orders/client.py">deactivate</a>(...) -&gt; AsyncHttpResponse[Order]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Returns an active order to `draft` and voids its credit grants. An order with a fee priced by a rate card can't return to draft and returns `order_has_rate_card_fee` — use pre-start amendments, End, or Cancel instead. For other orders, deactivate is only allowed before anything is billed: an order that has started, or has an invoice of any status, is `order_already_billed`; change it with an amendment instead. Deactivating an order that isn't `active` is `status_conflict`; while another change to it is in progress it is `order_locked`, retried with the same Idempotency-Key. Returns the order, now a `draft` with `activatedAt` null. If billing's answer doesn't arrive (it times out, or the connection fails after the request may have been sent), it is `order_change_unconfirmed`, which the same key replays: retrieve the order to see whether the change was made, and use a new key to try again. `{order}` takes the order's `ord_` ID.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.orders.deactivate(
    order="order",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**order:** `str` — A Paid ID, external ID or resource key, as supported by the referenced resource.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

## amendments
<details><summary><code>client.amendments.<a href="src/paid/amendments/client.py">list</a>(...) -&gt; AsyncPager[Amendment, AmendmentList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Lists the order's amendments, newest first, scheduled and canceled ones included. A canceled amendment is listed once, with `status: "canceled"` and its `canceledAt`. An amendment made outside the Date Versioned API is listed with `source.type: "other"` and no `changes`. `{order}` takes the order's `ord_` ID or your `externalId`.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.amendments.list(
    order="ord_5Kp2Wz",
)
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**order:** `str` — The order's `ord_` ID or your `externalId`.
    
</dd>
</dl>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page. Omit it for the first page.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.amendments.<a href="src/paid/amendments/client.py">create</a>(...) -&gt; AsyncHttpResponse[Amendment]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Applies exactly the changes previewed with `previewToken`: send the same `changes`, `effectiveAt` and `proration` as the preview. Increments the order's `version`. Without `effectiveAt` they take effect now and the amendment is `completed`; with a later day it is `scheduled` until then, and can be canceled. A scheduled amendment dated later than this one that changes the same lines fails it with 409 `scheduled_amendment_conflict`. Fails with `preview_stale` if the order changed since the preview, or `order_version_mismatch` since `expectedVersion`; preview again and retry. Returns `503` `billing_unavailable`, with nothing changed, if billing can't be reached; `order_change_unconfirmed` if billing didn't answer and may still apply it; and `order_read_back_failed` if the amendment was made but couldn't be read back. The same Idempotency-Key replays either of the last two, so list the order's amendments rather than retry. `{order}` takes the order's `ord_` ID or your `externalId`.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import (
    AmendmentChange_AddLine,
    OrderLineInput_Price,
    OrderPriceLine,
    Paid,
)

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.amendments.create(
    order="ord_5Kp2Wz",
    changes=[
        AmendmentChange_AddLine(
            add_line=OrderLineInput_Price(
                price=OrderPriceLine(
                    price="price",
                ),
            ),
        )
    ],
    preview_token="previewToken",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**order:** `str` — The order's `ord_` ID or your `externalId`.
    
</dd>
</dl>

<dl>
<dd>

**changes:** `typing.Sequence[AmendmentChange]` — The changes to make, applied together in one amendment, in order.
    
</dd>
</dl>

<dl>
<dd>

**preview_token:** `str` — The `previewToken` from previewing exactly these changes.
    
</dd>
</dl>

<dl>
<dd>

**commits:** `typing.Optional[typing.Sequence[InlineCommit]]` — Commits to add with the amendment. Not taken yet: any is `amendment_change_not_supported`.
    
</dd>
</dl>

<dl>
<dd>

**effective_at:** `typing.Optional[dt.datetime]` — When the amendment takes effect: midnight UTC of a day from today to the order's `endsAt`. Any other time of day is refused, never rounded. Leave it out to apply the changes now. A later day schedules the amendment, which can be canceled until then. An amendment of negotiated pricing alone applies when it is created, each entry from its own dates: `effectiveAt` dates it, and may be any day from the start of the order's open billing period.
    
</dd>
</dl>

<dl>
<dd>

**expected_version:** `typing.Optional[int]` — The order `version` you read; a different current version is `order_version_mismatch`. Leave it out to amend whatever the version.
    
</dd>
</dl>

<dl>
<dd>

**metadata:** `typing.Optional[typing.Dict[str, str]]` — String key-value pairs of your own, such as a CRM deal or change ticket, up to 500 characters per value. Returned on the amendment.
    
</dd>
</dl>

<dl>
<dd>

**proration:** `typing.Optional[CreateAmendmentRequestProration]` — `prorate` credits and charges recurring fees billed in advance for the part of the period the change covers; `none` changes them from `effectiveAt` with no credit or charge.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.amendments.<a href="src/paid/amendments/client.py">retrieve</a>(...) -&gt; AsyncHttpResponse[Amendment]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Returns one amendment: the changes it applied, when it takes or took effect (`effectiveAt`), its `status`, the order version after it (`versionAfter`) and its `source`. `{order}` takes the order's `ord_` ID or your `externalId`, and `{amendment}` the amendment's `amd_` ID.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.amendments.retrieve(
    order="ord_5Kp2Wz",
    amendment="amd_6Tg2Np",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**order:** `str` — The order's `ord_` ID or your `externalId`.
    
</dd>
</dl>

<dl>
<dd>

**amendment:** `str` — The amendment's `amd_` ID.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.amendments.<a href="src/paid/amendments/client.py">preview</a>(...) -&gt; AsyncHttpResponse[AmendmentPreview]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Calculates the effect of `changes` on the order without applying anything. Billing calculates every amount: the proration credits and charges in `moneyEffects`, and a `previewToken` for creating the amendment. A read sent as a POST: it needs `orders:read` and is safe to retry. Returns `503` if billing can't be reached. `{order}` takes the order's `ord_` ID or your `externalId`.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import (
    AmendmentChange_AddLine,
    OrderLineInput_Price,
    OrderPriceLine,
    Paid,
)

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.amendments.preview(
    order="ord_5Kp2Wz",
    changes=[
        AmendmentChange_AddLine(
            add_line=OrderLineInput_Price(
                price=OrderPriceLine(
                    price="price",
                ),
            ),
        )
    ],
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**order:** `str` — The order's `ord_` ID or your `externalId`.
    
</dd>
</dl>

<dl>
<dd>

**changes:** `typing.Sequence[AmendmentChange]` — The changes to make, applied together in one amendment, in order.
    
</dd>
</dl>

<dl>
<dd>

**commits:** `typing.Optional[typing.Sequence[InlineCommit]]` — Commits to add with the amendment. Not taken yet: any is `amendment_change_not_supported`.
    
</dd>
</dl>

<dl>
<dd>

**effective_at:** `typing.Optional[dt.datetime]` — When the amendment takes effect: midnight UTC of a day from today to the order's `endsAt`. Any other time of day is refused, never rounded. Leave it out to apply the changes now. A later day schedules the amendment, which can be canceled until then. An amendment of negotiated pricing alone applies when it is created, each entry from its own dates: `effectiveAt` dates it, and may be any day from the start of the order's open billing period.
    
</dd>
</dl>

<dl>
<dd>

**expected_version:** `typing.Optional[int]` — The order `version` you read; a different current version is `order_version_mismatch`. Leave it out to amend whatever the version.
    
</dd>
</dl>

<dl>
<dd>

**proration:** `typing.Optional[PreviewAmendmentRequestProration]` — `prorate` credits and charges recurring fees billed in advance for the part of the period the change covers; `none` changes them from `effectiveAt` with no credit or charge.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.amendments.<a href="src/paid/amendments/client.py">cancel</a>(...) -&gt; AsyncHttpResponse[Amendment]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Withdraws a `scheduled` amendment before its `effectiveAt`: the order goes back to what it was before it, and the amendment is `canceled`, with `canceledAt` set. An amendment that has taken effect, or was canceled, can't be canceled (409 `status_conflict`). When a later scheduled amendment changes the same lines, cancel that one first (409 `newer_scheduled_amendment_exists`). `{order}` takes the order's `ord_` ID or your `externalId`, and `{amendment}` the amendment's `amd_` ID.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.amendments.cancel(
    order="ord_5Kp2Wz",
    amendment="amd_6Tg2Np",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**order:** `str` — The order's `ord_` ID or your `externalId`.
    
</dd>
</dl>

<dl>
<dd>

**amendment:** `str` — The amendment's `amd_` ID.
    
</dd>
</dl>

<dl>
<dd>

**expected_version:** `typing.Optional[int]` — The order `version` you read; a different current version is `order_version_mismatch`. Leave it out to cancel whatever the order's version.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

## products
<details><summary><code>client.products.<a href="src/paid/products/client.py">list</a>(...) -&gt; AsyncPager[Product, ProductList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Lists products newest first. Filter by `active` or `externalId`. Archived products are left out unless `includeArchived` is `true`.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.products.list()
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**active:** `typing.Optional[ListProductsRequestActive]` — Filter by availability.
    
</dd>
</dl>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page. Omit it for the first page.
    
</dd>
</dl>

<dl>
<dd>

**external_id:** `typing.Optional[str]` — Your stable identifier, 1 to 255 characters.
    
</dd>
</dl>

<dl>
<dd>

**include_archived:** `typing.Optional[ListProductsRequestIncludeArchived]` — Pass `true` to include archived objects.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.products.<a href="src/paid/products/client.py">create</a>(...) -&gt; AsyncHttpResponse[Product]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Creates a product: the catalog entry that prices, rate cards, orders and events point at. A product has no pricing of its own; price it with prices or rate cards. `active` defaults to `true`. `externalId` is optional, and must be unique across your products, archived ones included, compared exactly, case included: a taken one is `resource_exists`.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.products.create(
    name="name",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**name:** `str` — The resource name.
    
</dd>
</dl>

<dl>
<dd>

**active:** `typing.Optional[bool]` — Available for new orders and checkout; defaults to true.
    
</dd>
</dl>

<dl>
<dd>

**description:** `typing.Optional[str]` — What the resource represents.
    
</dd>
</dl>

<dl>
<dd>

**display_name:** `typing.Optional[str]` — What your customers see on invoices, credit notes, checkout and the portal; null uses the resource name.
    
</dd>
</dl>

<dl>
<dd>

**external_id:** `typing.Optional[str]` — Your stable identifier, 1 to 255 characters after surrounding spaces are removed, unique across your products, archived ones included, and compared exactly, case included. Can't be cleared once set.
    
</dd>
</dl>

<dl>
<dd>

**metadata:** `typing.Optional[typing.Dict[str, str]]` — String key-value pairs of your own, up to 500 characters per value. Always updatable.
    
</dd>
</dl>

<dl>
<dd>

**product_code:** `typing.Optional[str]` — Your accounting or SKU code.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.products.<a href="src/paid/products/client.py">search</a>(...) -&gt; AsyncPager[Product, ProductList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Finds products by conditions on their fields, such as part of a `name`, `productCode` or `description`, with `or` groups, and returns them as the list does: a page, newest first. Every entry of `filters` must hold. Archived products are left out unless `includeArchived` is `true`. A read, sent as a POST because the conditions are a structured body: it creates nothing and is safe to retry. Use `products.list` when a list filter is all you need.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid, SearchProductsCondition, SearchProductsGroup

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.products.search(
    filters=[
        SearchProductsCondition(
            field="active",
            op="eq",
            values=["true"],
        ),
        SearchProductsGroup(
            or_=[
                SearchProductsCondition(
                    field="name",
                    op="contains",
                    values=["agent"],
                ),
                SearchProductsCondition(
                    field="productCode",
                    op="startsWith",
                    values=["agt"],
                ),
            ],
        ),
    ],
    limit=20,
)
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page, sent with the same `filters`. Leave it out, or send null, for the first page.
    
</dd>
</dl>

<dl>
<dd>

**filters:** `typing.Optional[typing.Sequence[SearchProductsRequestFiltersItem]]` — Up to 20 entries, every one of which must hold: a condition `{ field, op, values }`, or a group `{ "or": [conditions] }` that holds when at least one of its conditions does. Leave it out, or send `[]`, to match every object, as the list does.
    
</dd>
</dl>

<dl>
<dd>

**include_archived:** `typing.Optional[bool]` — `true` to include archived objects. `false`, or leaving it out, leaves them out, as the list does.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.products.<a href="src/paid/products/client.py">retrieve</a>(...) -&gt; AsyncHttpResponse[Product]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Returns one product, archived or not. Its prices and rate cards aren't embedded; list them with the `product` filter. `{product}` takes the product's `prod_` ID or your `externalId`. A value starting `prod_` is tried as a Paid ID first.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.products.retrieve(
    product="product",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**product:** `str` — A Paid ID, external ID or resource key, as supported by the referenced resource.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.products.<a href="src/paid/products/client.py">update</a>(...) -&gt; AsyncHttpResponse[Product]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Changes only the fields sent; an update that changes nothing returns the product as it is and writes nothing. An archived product can't be changed: `resource_archived`. `metadata` replaces the whole map, and is refused (`invalid_request`) for a product whose saved metadata holds values other than strings. `externalId` can change but can't be cleared. A taken one is `resource_exists`, archived products included, and a change is refused with `external_id_scopes_meter` while an emitting warehouse meter is scoped to the product. After a change, a signal sent under the old ID is stored with no product: it is not refused, and it no longer counts for this product. The old ID is free at once for another product, and signals sent under it then count for that product. Past signals, orders and invoices stay with the product. `{product}` takes the product's `prod_` ID or your `externalId`. A value starting `prod_` is tried as a Paid ID first.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.products.update(
    product="product",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**product:** `str` — A Paid ID, external ID or resource key, as supported by the referenced resource.
    
</dd>
</dl>

<dl>
<dd>

**active:** `typing.Optional[bool]` — Available for new orders and checkout.
    
</dd>
</dl>

<dl>
<dd>

**description:** `typing.Optional[str]` — What the resource represents.
    
</dd>
</dl>

<dl>
<dd>

**display_name:** `typing.Optional[str]` — What your customers see on invoices, credit notes, checkout and the portal; null uses the resource name.
    
</dd>
</dl>

<dl>
<dd>

**external_id:** `typing.Optional[str]` — Your stable identifier, 1 to 255 characters after surrounding spaces are removed, unique across your products, archived ones included, and compared exactly, case included; a taken one is `resource_exists`. Can't be cleared. Changing it is refused with `external_id_scopes_meter` while an emitting warehouse meter is scoped to the product. After a change, a signal sent under the old ID is stored with no product: it is not refused, and it no longer counts for this product. The old ID is free at once, and another product can take it; signals sent under it then count for that product. Past signals, orders and invoices stay with the product.
    
</dd>
</dl>

<dl>
<dd>

**metadata:** `typing.Optional[typing.Dict[str, str]]` — String key-value pairs of your own, up to 500 characters per value. Replaces the whole map; `{}` clears it. Refused for a product whose saved metadata holds values other than strings.
    
</dd>
</dl>

<dl>
<dd>

**name:** `typing.Optional[str]` — The resource name.
    
</dd>
</dl>

<dl>
<dd>

**product_code:** `typing.Optional[str]` — Your accounting or SKU code.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.products.<a href="src/paid/products/client.py">archive</a>(...) -&gt; AsyncHttpResponse[Product]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Archives the product, which can't be undone through the API. Nothing blocks it. The product stays readable and on its invoices, running orders keep billing it, and its `externalId` stays reserved. Archiving an archived product is `status_conflict`; a retry with the same `Idempotency-Key` replays the first archive's response instead. `{product}` takes the product's `prod_` ID or your `externalId`. A value starting `prod_` is tried as a Paid ID first.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.products.archive(
    product="product",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**product:** `str` — A Paid ID, external ID or resource key, as supported by the referenced resource.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

## segments
<details><summary><code>client.segments.<a href="src/paid/segments/client.py">list</a>(...) -&gt; AsyncPager[Segment, SegmentList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Lists segments, newest first. Archived segments are left out unless `includeArchived` is `true`.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.segments.list()
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page. Omit it for the first page.
    
</dd>
</dl>

<dl>
<dd>

**include_archived:** `typing.Optional[ListSegmentsRequestIncludeArchived]` — Pass `true` to include archived objects.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.segments.<a href="src/paid/segments/client.py">create</a>(...) -&gt; AsyncHttpResponse[Segment]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Creates a named set of customers, such as key accounts or EMEA. `key` must be unique in the account, archived segments included, and cannot change. An account has at most 500 segments, archived ones included. Put a customer in it with `segments` when creating the customer, or `addSegments` when updating one.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.segments.create(
    key="key_accounts",
    name="Key accounts",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**key:** `str` — Your stable name for the segment, 1 to 64 lowercase letters, digits and `_`. Unique on your account, archived segments included. Immutable. Accepted wherever a segment is named.
    
</dd>
</dl>

<dl>
<dd>

**name:** `str` — Display name, shown in the dashboard. Customers never see it.
    
</dd>
</dl>

<dl>
<dd>

**description:** `typing.Optional[str]` — What the segment is for, up to 500 characters, or null.
    
</dd>
</dl>

<dl>
<dd>

**metadata:** `typing.Optional[typing.Dict[str, str]]` — String key-value pairs of your own, up to 500 characters per value. Always updatable.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.segments.<a href="src/paid/segments/client.py">retrieve</a>(...) -&gt; AsyncHttpResponse[Segment]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Returns one segment, archived or not. `{segment}` takes the segment's `seg_` ID or its `key`. A value starting `seg_` is tried as a Paid ID first.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.segments.retrieve(
    segment="key_accounts",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**segment:** `str` — The segment's `seg_` ID or its `key`.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.segments.<a href="src/paid/segments/client.py">update</a>(...) -&gt; AsyncHttpResponse[Segment]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Changes only the fields sent: `name`, `description` or `metadata`. `key` cannot change. An archived segment cannot be changed. `{segment}` takes the segment's `seg_` ID or its `key`. A value starting `seg_` is tried as a Paid ID first.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.segments.update(
    segment="key_accounts",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**segment:** `str` — The segment's `seg_` ID or its `key`.
    
</dd>
</dl>

<dl>
<dd>

**description:** `typing.Optional[str]` — What the segment is for, up to 500 characters, or null.
    
</dd>
</dl>

<dl>
<dd>

**metadata:** `typing.Optional[typing.Dict[str, str]]` — String key-value pairs of your own, up to 500 characters per value. Always updatable.
    
</dd>
</dl>

<dl>
<dd>

**name:** `typing.Optional[str]` — Display name, shown in the dashboard. Customers never see it.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.segments.<a href="src/paid/segments/client.py">archive</a>(...) -&gt; AsyncHttpResponse[Segment]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Archives the segment and removes it from every customer. It stays readable and its `key` stays reserved, and it can't be added to a customer again. Archiving an archived segment is `status_conflict`. `{segment}` takes the segment's `seg_` ID or its `key`. A value starting `seg_` is tried as a Paid ID first.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.segments.archive(
    segment="key_accounts",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**segment:** `str` — The segment's `seg_` ID or its `key`.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

## alerts
<details><summary><code>client.alerts.<a href="src/paid/alerts/client.py">list</a>(...) -&gt; AsyncPager[Alert, AlertList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Lists alerts, newest first, filtered by type, customer, `appliesToType` or credit currency. Archived alerts are left out unless `includeArchived` is set. To see which balances are below a threshold now, list credit balances with `available[lte]` or `percentAvailable[lte]`.

Needs `Paid-Beta: alerts=v1`.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.alerts.list()
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**applies_to_type:** `typing.Optional[ListAlertsRequestAppliesToType]` — Only alerts whose `appliesTo.type` is this.
    
</dd>
</dl>

<dl>
<dd>

**credit_currency:** `typing.Optional[str]` — Only `creditBalance` alerts on this credit currency, by `key` or `cc_` ID.
    
</dd>
</dl>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page. Omit it for the first page.
    
</dd>
</dl>

<dl>
<dd>

**customer:** `typing.Optional[str]` — Every alert that watches this customer: its customer alerts and the account alerts. A `cus_` ID, your own ID for it or an alias.
    
</dd>
</dl>

<dl>
<dd>

**include_archived:** `typing.Optional[ListAlertsRequestIncludeArchived]` — Pass `true` to include archived objects.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**type:** `typing.Optional[ListAlertsRequestType]` — Only alerts of this type. Expect new values.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.alerts.<a href="src/paid/alerts/client.py">create</a>(...) -&gt; AsyncHttpResponse[Alert]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Creates a threshold on a figure Paid keeps for one customer, or for every customer. `type: creditBalance`, the only type today, watches a balance in one credit currency: when a change takes it from above the threshold to at or below it, Paid sends a `creditBalance.alertTriggered` webhook event, usually within seconds; when it rises back above, `creditBalance.alertCleared`. An alert fires only on a crossing, never for a balance already below its threshold when the alert is created, and it only notifies: it never stops spending.

Needs `Paid-Beta: alerts=v1`.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import (
    AlertAppliesToInput_Customer,
    AlertAppliesToInputCustomerCustomer,
    CreateAlertRequest_CreditBalance,
    CreateAlertRequestCreditBalanceCreditBalance,
    CreditBalanceAlertThreshold_Available,
    CreditBalanceAlertThresholdAvailableAvailable,
    Paid,
)

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.alerts.create(
    request=CreateAlertRequest_CreditBalance(
        applies_to=AlertAppliesToInput_Customer(
            customer=AlertAppliesToInputCustomerCustomer(
                customer="cus_8HqL2xT",
            ),
        ),
        credit_balance=CreateAlertRequestCreditBalanceCreditBalance(
            credit_currency="framewise_credits",
            threshold=CreditBalanceAlertThreshold_Available(
                available=CreditBalanceAlertThresholdAvailableAvailable(
                    value="1500",
                ),
            ),
        ),
        name="30 seconds of runway",
    ),
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**request:** `CreateAlertRequest` 
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.alerts.<a href="src/paid/alerts/client.py">retrieve</a>(...) -&gt; AsyncHttpResponse[Alert]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Retrieves an alert by its `alrt_` ID, archived ones included.

Needs `Paid-Beta: alerts=v1`.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.alerts.retrieve(
    alert="alert",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**alert:** `str` — The alert's `alrt_` ID.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.alerts.<a href="src/paid/alerts/client.py">update</a>(...) -&gt; AsyncHttpResponse[Alert]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Changes an alert's name, threshold or metadata. A balance already at or below a new threshold fires nothing until it rises above it and falls again; one the alert has triggered on that is above the new threshold is cleared. `type`, `appliesTo` and `creditCurrency` can't change.

Needs `Paid-Beta: alerts=v1`.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.alerts.update(
    alert="alert",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**alert:** `str` — The alert's `alrt_` ID.
    
</dd>
</dl>

<dl>
<dd>

**credit_balance:** `typing.Optional[UpdateAlertRequestCreditBalance]` — For a `creditBalance` alert: its new threshold.
    
</dd>
</dl>

<dl>
<dd>

**metadata:** `typing.Optional[typing.Dict[str, str]]` — String key-value pairs of your own, up to 500 characters per value. Always updatable.
    
</dd>
</dl>

<dl>
<dd>

**name:** `typing.Optional[str]` — What the alert is for, for people. Not shown to customers.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.alerts.<a href="src/paid/alerts/client.py">archive</a>(...) -&gt; AsyncHttpResponse[Alert]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Archives an alert. It never fires again, and stays readable, since webhook events name it in `context.alert`.

Needs `Paid-Beta: alerts=v1`.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.alerts.archive(
    alert="alert",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**alert:** `str` — The alert's `alrt_` ID.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

## CreditCurrencies
<details><summary><code>client.credit_currencies.<a href="src/paid/credit_currencies/client.py">list</a>(...) -&gt; AsyncPager[CreditCurrency, CreditCurrencyList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Lists credit currencies, newest first. Archived credit currencies are left out unless `includeArchived` is `true`.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.credit_currencies.list()
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page. Omit it for the first page.
    
</dd>
</dl>

<dl>
<dd>

**include_archived:** `typing.Optional[ListCreditCurrenciesRequestIncludeArchived]` — Pass `true` to include archived objects.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.credit_currencies.<a href="src/paid/credit_currencies/client.py">create</a>(...) -&gt; AsyncHttpResponse[CreditCurrency]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Creates your own unit that credits are granted and spent in, such as Framewise credits. `key` is 1 to 64 lowercase letters, digits, `_` and `-`. It must be unique in the account, archived credit currencies included (`resource_exists`), and can't be an ISO 4217 currency code (`credit_currency_key_reserved`). `key` never changes.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.credit_currencies.create(
    key="framewise_credits",
    name="Framewise credits",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**key:** `str` — Your stable name for the credit currency. Unique on your account, archived credit currencies included, and immutable. Accepted wherever a credit currency is named. 1 to 64 lowercase letters, digits, `_` and `-`, and not an ISO 4217 currency code.
    
</dd>
</dl>

<dl>
<dd>

**name:** `str` — The credit currency's name, such as Framewise credits. 1 to 255 characters.
    
</dd>
</dl>

<dl>
<dd>

**description:** `typing.Optional[str]` — What the credit currency is for, or null.
    
</dd>
</dl>

<dl>
<dd>

**display_name:** `typing.Optional[str]` — The name your customers see, or null to use `name`. Stored and returned; nothing shows it yet. Up to 250 characters.
    
</dd>
</dl>

<dl>
<dd>

**metadata:** `typing.Optional[typing.Dict[str, str]]` — String key-value pairs of your own, up to 500 characters per value. Always updatable.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.credit_currencies.<a href="src/paid/credit_currencies/client.py">retrieve</a>(...) -&gt; AsyncHttpResponse[CreditCurrency]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Returns one credit currency, archived or not. `{creditCurrency}` takes the credit currency's `cc_` ID or its `key`. A value starting `cc_` is tried as a Paid ID first.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.credit_currencies.retrieve(
    credit_currency="framewise_credits",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**credit_currency:** `str` — The credit currency's `cc_` ID or its `key`.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.credit_currencies.<a href="src/paid/credit_currencies/client.py">update</a>(...) -&gt; AsyncHttpResponse[CreditCurrency]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Changes only the fields sent: `name`, `displayName`, `description` and `metadata`. `metadata` replaces the whole map, and `displayName: null` clears it. `key` can't be changed. An archived credit currency can't be updated (`resource_archived`). An update that changes nothing returns the credit currency as it is. `{creditCurrency}` takes the credit currency's `cc_` ID or its `key`. A value starting `cc_` is tried as a Paid ID first.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.credit_currencies.update(
    credit_currency="framewise_credits",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**credit_currency:** `str` — The credit currency's `cc_` ID or its `key`.
    
</dd>
</dl>

<dl>
<dd>

**description:** `typing.Optional[str]` — What the credit currency is for, or null.
    
</dd>
</dl>

<dl>
<dd>

**display_name:** `typing.Optional[str]` — The name your customers see, or null to use `name`. Stored and returned; nothing shows it yet. Up to 250 characters.
    
</dd>
</dl>

<dl>
<dd>

**metadata:** `typing.Optional[typing.Dict[str, str]]` — String key-value pairs of your own, up to 500 characters per value. Always updatable.
    
</dd>
</dl>

<dl>
<dd>

**name:** `typing.Optional[str]` — The credit currency's name, such as Framewise credits. 1 to 255 characters.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.credit_currencies.<a href="src/paid/credit_currencies/client.py">archive</a>(...) -&gt; AsyncHttpResponse[CreditCurrency]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Archives the credit currency. From then on it is refused for new use: new manual grants, new prices, products and plans that don't already use it, and new negotiated overage entries. Grants already made in it keep spending. Archiving an archived credit currency is `status_conflict`. `{creditCurrency}` takes the credit currency's `cc_` ID or its `key`. A value starting `cc_` is tried as a Paid ID first.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.credit_currencies.archive(
    credit_currency="framewise_credits",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**credit_currency:** `str` — The credit currency's `cc_` ID or its `key`.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.credit_currencies.<a href="src/paid/credit_currencies/client.py">unarchive</a>(...) -&gt; AsyncHttpResponse[CreditCurrency]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Makes the credit currency usable again for new grants, prices, products, plans and overage entries. Unarchiving a credit currency that isn't archived is `status_conflict`. `{creditCurrency}` takes the credit currency's `cc_` ID or its `key`. A value starting `cc_` is tried as a Paid ID first.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.credit_currencies.unarchive(
    credit_currency="framewise_credits",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**credit_currency:** `str` — The credit currency's `cc_` ID or its `key`.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

## CreditBalances
<details><summary><code>client.credit_balances.<a href="src/paid/credit_balances/client.py">list</a>(...) -&gt; AsyncPager[CreditBalance, ListCreditBalancesResponse]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Lists what each customer can spend now, one balance per customer and credit currency with a grant that can be spent now. Filter by `customer` and `creditCurrency` for a single balance. `available[lte]` and `percentAvailable[lte]` find customers nearing their limit; unlimited balances never match them. They only filter: the list is in one order, by customer, newest first, then by credit currency key, with or without them. Which grants count is fixed at the list's `asOf` for every page; amounts are read when each page is read, and the order never depends on them, so paging never skips or repeats a balance. A balance whose amounts cross an `[lte]` filter between pages can be in or out of a later page. Credits granted to a seat are not in this version. `billing_unavailable` when the balances can't be read; retry.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.credit_balances.list(
    available_lte="1000",
    credit_currency="framewise_credits",
    customer="cus_W4bT3c",
    percent_available_lte="20",
)
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**available_lte:** `typing.Optional[str]` — Only balances with `available` at or below this amount. Unlimited balances never match.
    
</dd>
</dl>

<dl>
<dd>

**credit_currency:** `typing.Optional[str]` — Only balances in this credit currency: its `key` or its `cc_` ID.
    
</dd>
</dl>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page. Omit it for the first page.
    
</dd>
</dl>

<dl>
<dd>

**customer:** `typing.Optional[str]` — Only this customer's balances: its `cus_` ID, your `externalId`, or one of its aliases.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**percent_available_lte:** `typing.Optional[str]` — Only balances with `percentAvailable` at or below this percentage. Unlimited balances never match.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

## CreditGrants
<details><summary><code>client.credit_grants.<a href="src/paid/credit_grants/client.py">list</a>(...) -&gt; AsyncPager[CreditGrant, CreditGrantList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Lists credit grants across the account, newest first. Filter by `customer`, `creditCurrency`, `status`, `source` or `order`. Each grant reports its granted amount, usage excluding overage, spendable `available` (respecting any active rollover cap), `overage`, `voided` and `expired` totals, and lifecycle `status`. Credits granted to a seat are not in this version. A page that takes longer than its 5-second time limit to read is refused with `query_too_large`, never cut short; add filters such as `customer`, `order` or `creditCurrency` and retry. When too many long reads run at once the answer is 429 `rate_limited`, with a `Retry-After`. `billing_unavailable` when spendable amounts can't be read from billing; retry.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.credit_grants.list()
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**credit_currency:** `typing.Optional[str]` — Filter to one credit currency, by key or `cc_` ID.
    
</dd>
</dl>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page. Omit it for the first page.
    
</dd>
</dl>

<dl>
<dd>

**customer:** `typing.Optional[str]` — Filter to one customer, by `cus_` ID, external ID or alias.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**order:** `typing.Optional[str]` — Only grants from this order, by `ord_` ID or external ID.
    
</dd>
</dl>

<dl>
<dd>

**source:** `typing.Optional[ListCreditGrantsRequestSource]` — Filter by grant source (`purchased`, `promotion` or `manual`).
    
</dd>
</dl>

<dl>
<dd>

**status:** `typing.Optional[ListCreditGrantsRequestStatus]` — Filter by grant lifecycle status.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.credit_grants.<a href="src/paid/credit_grants/client.py">create</a>(...) -&gt; AsyncHttpResponse[CreditGrant]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Creates a manual credit grant for an active customer in an active credit currency. Requires an `Idempotency-Key` header so retries never grant twice. `startsAt` defaults to now. A future `startsAt` creates a `scheduled` grant: its credits can't be spent before then, and it never pays for overage from before `startsAt`. A scheduled grant can be voided before it starts. `endsAt`, when set, must be UTC midnight (`T00:00:00Z`); leave it out or send `null` for credits that never expire. `billing_unavailable` when billing couldn't be reached and nothing changed (key released; retry); `credit_grant_change_unconfirmed` when billing may have acted (stored against the key); `credit_grant_read_back_failed` when billing committed the grant but it couldn't be read back, or its balance wasn't recorded so the credit grant endpoints can't show it (stored against the key; don't retry with a new key).
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.credit_grants.create(
    amount="5000",
    credit_currency="squint_credits",
    customer="cus_W4bT3c",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**amount:** `str` — Positive exact credit amount to grant.
    
</dd>
</dl>

<dl>
<dd>

**credit_currency:** `str` — The credit currency to grant, by key or `cc_` ID.
    
</dd>
</dl>

<dl>
<dd>

**customer:** `str` — The customer to grant credits to (`cus_` ID, external ID or alias).
    
</dd>
</dl>

<dl>
<dd>

**ends_at:** `typing.Optional[dt.datetime]` — When the grant ends and its unspent credits expire; must be UTC midnight (`T00:00:00Z`). `null` means it never ends.
    
</dd>
</dl>

<dl>
<dd>

**note:** `typing.Optional[str]` — Optional internal note explaining why credits were granted (trimmed, up to 300 characters).
    
</dd>
</dl>

<dl>
<dd>

**starts_at:** `typing.Optional[dt.datetime]` — When credits become available; defaults to now. A future time creates a `scheduled` grant.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.credit_grants.<a href="src/paid/credit_grants/client.py">retrieve</a>(...) -&gt; AsyncHttpResponse[CreditGrant]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Returns one credit grant with its figures, terms and lifecycle status. `{creditGrant}` takes the grant's `cgr_` ID.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.credit_grants.retrieve(
    credit_grant="cgr_9xT1aB",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**credit_grant:** `str` — The credit grant's `cgr_` ID.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.credit_grants.<a href="src/paid/credit_grants/client.py">void</a>(...) -&gt; AsyncHttpResponse[CreditGrant]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Voids a manual credit grant early and forfeits any remaining balance. Credits already spent stay spent. `forfeitRemaining: true` is always required on void, whether or not credits remain. Only single-customer manual grants can be voided. `{creditGrant}` takes the grant's `cgr_` ID.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.credit_grants.void(
    credit_grant="cgr_9xT1aB",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**credit_grant:** `str` — The credit grant's `cgr_` ID.
    
</dd>
</dl>

<dl>
<dd>

**forfeit_remaining:** `typing.Optional[bool]` — Must be `true` to confirm voiding the grant and forfeiting any remaining credits. Always required on every void, whether or not credits remain.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

## CreditTransactions
<details><summary><code>client.credit_transactions.<a href="src/paid/credit_transactions/client.py">list</a>(...) -&gt; AsyncPager[CreditTransaction, CreditTransactionList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Lists the entries of the credit ledger: every grant, spend, expiry and void of one, each with its `type` and a `reason` that is never null. Newest first by `createdAt`, the date an entry is listed at, then by the order the entries were written. Filter by `customer`, `creditCurrency`, `type`, `creditGrant` (requires `Paid-Beta: credit_grants=v1`) or a `createdAt` range, on the date each entry is listed at, the same value as its `createdAt`. Credits that belong to a seat, and entries in no credit currency, are not listed. A page that takes longer than its 5-second time limit to read is refused with `query_too_large`, never cut short. A `createdAt` range, `customer` and `type` keep a page fast. A `creditCurrency` that no recent entry is in, or a `creditGrant` with few entries among many of its customer's, can answer `query_too_large`: add `customer` or a `createdAt` range (around the grant's life, for `creditGrant`) and retry. When too many long reads run at once the answer is 429 `rate_limited`, with a `Retry-After`.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.credit_transactions.list()
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**created_at_gte:** `typing.Optional[dt.datetime]` — Only entries listed at or after this time: the date each entry is listed at, the same value as its `createdAt`, not `occurredAt`.
    
</dd>
</dl>

<dl>
<dd>

**created_at_lt:** `typing.Optional[dt.datetime]` — Only entries listed before this time: the date each entry is listed at, the same value as its `createdAt`, not `occurredAt`.
    
</dd>
</dl>

<dl>
<dd>

**credit_currency:** `typing.Optional[str]` — Only entries in this credit currency: its `cc_` ID or its key.
    
</dd>
</dl>

<dl>
<dd>

**credit_grant:** `typing.Optional[str]` — Only entries on this credit grant, by its `cgr_` ID. Requires `Paid-Beta: credit_grants=v1`.
    
</dd>
</dl>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page. Omit it for the first page.
    
</dd>
</dl>

<dl>
<dd>

**customer:** `typing.Optional[str]` — Only this customer's entries: its `cus_` ID, external ID or alias.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**type:** `typing.Optional[ListCreditTransactionsRequestType]` — What the entry does to the grant's credits: `grant` adds them, `grantVoid` takes back what a grant gave, `spend` uses them, `spendVoid` undoes a spend, and `expiry` forfeits what was left when a grant ended. More types may be added.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.credit_transactions.<a href="src/paid/credit_transactions/client.py">retrieve</a>(...) -&gt; AsyncHttpResponse[CreditTransaction]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Returns one credit ledger entry. Entries are read-only; credits change through grants and usage. Credits that belong to a seat, and entries in no credit currency, are not listed. `{creditTransaction}` takes the entry's `ctxn_` ID.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.credit_transactions.retrieve(
    credit_transaction="creditTransaction",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**credit_transaction:** `str` — The credit transaction's `ctxn_` ID.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

## WebhookEndpoints
<details><summary><code>client.webhook_endpoints.<a href="src/paid/webhook_endpoints/client.py">list</a>(...) -&gt; AsyncPager[WebhookEndpoint, WebhookEndpointList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Lists the account's webhook endpoints, newest first.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.webhook_endpoints.list()
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page. Omit it for the first page.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**status:** `typing.Optional[ListWebhookEndpointsRequestStatus]` — `enabled` or `disabled`. Clients must accept unknown values.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.webhook_endpoints.<a href="src/paid/webhook_endpoints/client.py">create</a>(...) -&gt; AsyncHttpResponse[WebhookEndpointWithSecret]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Creates a URL Paid sends webhook events to. The response carries the signing secret; it isn't shown again.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.webhook_endpoints.create(
    enabled_events=["invoice.finalized", "invoice.paid"],
    url="https://hooks.clausebase.com/paid",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**enabled_events:** `typing.Sequence[str]` — The webhook event types to send, e.g. `invoice.paid`, or exactly `["*"]` for every type, including types added later. Changes take effect for webhook events created after the update.
    
</dd>
</dl>

<dl>
<dd>

**url:** `str` — Where webhook events are POSTed. `https` only, up to 2,048 characters, no credentials. The host must resolve only to public addresses; it's checked on save and again on every delivery. Redirects are not followed.
    
</dd>
</dl>

<dl>
<dd>

**api_version:** `typing.Optional[str]` — A released dated version. Defaults to the account's pinned version, not the request's `Paid-Version`.
    
</dd>
</dl>

<dl>
<dd>

**betas:** `typing.Optional[typing.Sequence[str]]` — Betas this endpoint opts into, as `name=vN`. A webhook event of a type that belongs to a beta is sent only to endpoints listing that beta, rendered in that beta version's shape. A type that is generally available on the endpoint's `apiVersion` needs no entry.
    
</dd>
</dl>

<dl>
<dd>

**description:** `typing.Optional[str]` — For people, up to 500 characters.
    
</dd>
</dl>

<dl>
<dd>

**metadata:** `typing.Optional[typing.Dict[str, str]]` — String key-value pairs of your own, up to 500 characters per value. Always updatable.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.webhook_endpoints.<a href="src/paid/webhook_endpoints/client.py">retrieve</a>(...) -&gt; AsyncHttpResponse[WebhookEndpoint]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Retrieves a webhook endpoint. Its `secret` is always null.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.webhook_endpoints.retrieve(
    webhook_endpoint="webhookEndpoint",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**webhook_endpoint:** `str` — The webhook endpoint's `whep_` ID.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.webhook_endpoints.<a href="src/paid/webhook_endpoints/client.py">delete</a>(...) -&gt; AsyncHttpResponse[DeletedResource]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Deletes a webhook endpoint, cancels its pending retries and deletes its secrets.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.webhook_endpoints.delete(
    webhook_endpoint="webhookEndpoint",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**webhook_endpoint:** `str` — The webhook endpoint's `whep_` ID.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.webhook_endpoints.<a href="src/paid/webhook_endpoints/client.py">update</a>(...) -&gt; AsyncHttpResponse[WebhookEndpoint]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Changes a webhook endpoint's URL, types, betas, description, status or metadata. Set `status` to `disabled` to stop deliveries and keep the configuration.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.webhook_endpoints.update(
    webhook_endpoint="webhookEndpoint",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**webhook_endpoint:** `str` — The webhook endpoint's `whep_` ID.
    
</dd>
</dl>

<dl>
<dd>

**api_version:** `typing.Optional[str]` — Can't change: sending it fails with `immutable_field`. A version upgrade is a new endpoint.
    
</dd>
</dl>

<dl>
<dd>

**betas:** `typing.Optional[typing.Sequence[str]]` — Betas this endpoint opts into, as `name=vN`. A webhook event of a type that belongs to a beta is sent only to endpoints listing that beta, rendered in that beta version's shape. A type that is generally available on the endpoint's `apiVersion` needs no entry.
    
</dd>
</dl>

<dl>
<dd>

**description:** `typing.Optional[str]` — For people, up to 500 characters.
    
</dd>
</dl>

<dl>
<dd>

**enabled_events:** `typing.Optional[typing.Sequence[str]]` — The webhook event types to send, e.g. `invoice.paid`, or exactly `["*"]` for every type, including types added later. Changes take effect for webhook events created after the update.
    
</dd>
</dl>

<dl>
<dd>

**metadata:** `typing.Optional[typing.Dict[str, str]]` — String key-value pairs of your own, up to 500 characters per value. Always updatable.
    
</dd>
</dl>

<dl>
<dd>

**status:** `typing.Optional[UpdateWebhookEndpointRequestStatus]` — `enabled` or `disabled`. Clients must accept unknown values.
    
</dd>
</dl>

<dl>
<dd>

**url:** `typing.Optional[str]` — Where webhook events are POSTed. `https` only, up to 2,048 characters, no credentials. The host must resolve only to public addresses; it's checked on save and again on every delivery. Redirects are not followed.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.webhook_endpoints.<a href="src/paid/webhook_endpoints/client.py">roll_secret</a>(...) -&gt; AsyncHttpResponse[WebhookEndpointWithSecret]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Mints a new signing secret, returned once. The previous secret keeps signing alongside it for 24 hours by default, so the receiver can deploy the new one without dropping deliveries.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.webhook_endpoints.roll_secret(
    webhook_endpoint="webhookEndpoint",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**webhook_endpoint:** `str` — The webhook endpoint's `whep_` ID.
    
</dd>
</dl>

<dl>
<dd>

**previous_secret_expires_after:** `typing.Optional[SecretOverlap]` 
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.webhook_endpoints.<a href="src/paid/webhook_endpoints/client.py">test</a>(...) -&gt; AsyncHttpResponse[WebhookEndpointTest]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Sends a `webhookEndpoint.test` webhook event to this endpoint only and answers with the outcome of that one attempt.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.webhook_endpoints.test(
    webhook_endpoint="webhookEndpoint",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**webhook_endpoint:** `str` — The webhook endpoint's `whep_` ID.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

## WebhookEvents
<details><summary><code>client.webhook_events.<a href="src/paid/webhook_events/client.py">list</a>(...) -&gt; AsyncPager[WebhookEvent, WebhookEventList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Lists the account's webhook events from the last 90 days, newest first, each with its deliveries. Filter by type, time, the object they're about, delivery status or endpoint to find what a receiver missed.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.webhook_events.list(
    object="inv_7Rk2Pd",
    type="invoice.finalized,invoice.paid",
    webhook_endpoint="whep_3Kd9Lq",
)
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**object:** `typing.Optional[str]` — Only webhook events about this object, by its Paid ID. Credit balance events are filed under their customer's `cus_` ID.
    
</dd>
</dl>

<dl>
<dd>

**created_at_gt:** `typing.Optional[dt.datetime]` — Created after this time.
    
</dd>
</dl>

<dl>
<dd>

**created_at_gte:** `typing.Optional[dt.datetime]` — Created at or after this time.
    
</dd>
</dl>

<dl>
<dd>

**created_at_lt:** `typing.Optional[dt.datetime]` — Created before this time.
    
</dd>
</dl>

<dl>
<dd>

**created_at_lte:** `typing.Optional[dt.datetime]` — Created at or before this time.
    
</dd>
</dl>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page. Omit it for the first page.
    
</dd>
</dl>

<dl>
<dd>

**delivery_status:** `typing.Optional[ListWebhookEventsRequestDeliveryStatus]` — Only webhook events with a delivery in this status.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**type:** `typing.Optional[str]` — One type, or several comma-separated.
    
</dd>
</dl>

<dl>
<dd>

**webhook_endpoint:** `typing.Optional[str]` — Only webhook events sent or being sent to this endpoint.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.webhook_events.<a href="src/paid/webhook_events/client.py">retrieve</a>(...) -&gt; AsyncHttpResponse[WebhookEvent]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Retrieves a webhook event with its deliveries, its `data` rendered in the request's `Paid-Version`.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.webhook_events.retrieve(
    webhook_event="webhookEvent",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**webhook_event:** `str` — The webhook event's `whevt_` ID.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.webhook_events.<a href="src/paid/webhook_events/client.py">resend</a>(...) -&gt; AsyncHttpResponse[WebhookEvent]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Queues one new delivery of a webhook event to one endpoint, with the same `id`, rendered in that endpoint's version. Use it after fixing a receiver.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.webhook_events.resend(
    webhook_event="webhookEvent",
    webhook_endpoint="whep_3Kd9Lq",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**webhook_event:** `str` — The webhook event's `whevt_` ID.
    
</dd>
</dl>

<dl>
<dd>

**webhook_endpoint:** `str` — The `whep_` ID of the one endpoint to send it to.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

## events
<details><summary><code>client.events.<a href="src/paid/events/client.py">list</a>(...) -&gt; AsyncPager[Event, EventList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Lists the account's events newest first, by `createdAt` (when Paid received them), ties broken by `id`, whichever API sent them. Without a `createdAt` range it covers the last 7 days, and a range may span at most 31. Filter by `customer`, `customerUnit`, `product`, `eventName` or `dedupeKey`, and with `eventName` by up to 5 payload values (`payload[run_id]=run_42`). Voided events and events a meter derived are left out. An event can take a few minutes to appear after it's created. Every page after the first reads the window the first page resolved, carried in its cursor. A page can hold fewer than `limit` events while `hasMore` is true, when an event's newest version no longer matches the filters. A page whose read runs past its time budget, or past the memory one read may use, is refused with `query_too_large`, never cut short: narrow the window or add a filter.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.events.list()
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**created_at_gte:** `typing.Optional[dt.datetime]` — Inclusive start of the receive window. Defaults to 7 days before `createdAt[lt]`; at most 31 days before it.
    
</dd>
</dl>

<dl>
<dd>

**created_at_lt:** `typing.Optional[dt.datetime]` — Exclusive end of the receive window, after `createdAt[gte]`. Defaults to now.
    
</dd>
</dl>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page. Omit it for the first page.
    
</dd>
</dl>

<dl>
<dd>

**customer:** `typing.Optional[str]` — Only this customer's events: a `cus_` ID, external ID or alias.
    
</dd>
</dl>

<dl>
<dd>

**customer_unit:** `typing.Optional[str]` — Only this unit's events: a `cu_` ID, or the unit's `externalId`. An `externalId` alone is accepted when only one customer's unit has it; when several customers' units do, it's `invalid_request`, so send `customer` too. A unit few events have can still read the whole window and answer `query_too_large`: narrow `createdAt[gte]` and `createdAt[lt]`.
    
</dd>
</dl>

<dl>
<dd>

**dedupe_key:** `typing.Optional[str]` — Only the event with this dedupe key, as it was sent, whichever key sent it. When more than 10 customers have customer-scoped API keys, it's `invalid_request` without `customer`, so send `customer` too.
    
</dd>
</dl>

<dl>
<dd>

**event_name:** `typing.Optional[str]` — Only events with this name.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**payload:** `typing.Optional[typing.Dict[str, str]]` — Only events whose payload value at a key equals the value sent, as text: `payload[run_id]=run_42`. The key is a top-level key or a dotted path (`payload[usage.model]`); a number or boolean matches its JSON text (`payload[step]=3`, `payload[retry]=true`). Up to 5 keys, each sent once, all of which must hold, with values up to 1,024 characters. Needs `eventName`. A value few events have can still read the whole window and answer `query_too_large`: send `customer` and narrow `createdAt[gte]` and `createdAt[lt]`.
    
</dd>
</dl>

<dl>
<dd>

**product:** `typing.Optional[str]` — Only this product's events: a `prod_` ID or external ID. A product few events have can still read the whole window and answer `query_too_large`: narrow `createdAt[gte]` and `createdAt[lt]`.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.events.<a href="src/paid/events/client.py">create</a>(...) -&gt; AsyncHttpResponse[CreatedEvent]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Records one usage event. `customer` takes a `cus_` ID, your external ID or an alias, `product` a `prod_` ID or your external ID, and `customerUnit` a `cu_` ID, the unit's `externalId` or an alias; the response returns Paid IDs, with what you sent in `sentAs`. A reference that names nothing is `reference_not_found`, an archived customer `resource_archived`; nothing is created for you. Answers `201` with the event, built from the request: it is readable through list and retrieve shortly after, usually within seconds. A `dedupeKey` the account already used, on this API or the legacy one (a customer-scoped key's own keys are kept apart for its customer), stores nothing and answers `200` with `duplicate: true`, the original event's `id` and `createdAt`, and the rest from this request. `creditHold` and `cost` are not accepted yet: an event that sends one is refused with `invalid_request`. The `Idempotency-Key` header is checked for format only and has no replay effect: `dedupeKey` is what makes a resend safe.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.events.create(
    customer="cus_8HqL2v",
    dedupe_key="msg_991",
    event_name="chat_message",
    product="prod_4Vn1Rq",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**customer:** `str` — The customer the event is for: a `cus_` ID, your external ID or an alias. The response returns the `cus_` ID.
    
</dd>
</dl>

<dl>
<dd>

**dedupe_key:** `str` — Your unique key for this event. An event whose key the account already used, on this API or the legacy one, or earlier in the same batch, is a duplicate and is not stored again. A key sent with a customer-scoped API key is kept apart for that customer: it is a duplicate only of one sent with a key scoped to the same customer, never of the same key sent with an account key.
    
</dd>
</dl>

<dl>
<dd>

**event_name:** `str` — The event's name, such as `chat_message`. Meters and usage prices select events by it.
    
</dd>
</dl>

<dl>
<dd>

**product:** `str` — The product the event is for: a `prod_` ID or your external ID. An archived product is accepted.
    
</dd>
</dl>

<dl>
<dd>

**cost:** `typing.Optional[typing.Sequence[EventCostInput]]` — Cost lines for the event. Not accepted yet: an event that sends it is refused with `invalid_request`.
    
</dd>
</dl>

<dl>
<dd>

**credit_hold:** `typing.Optional[str]` — The `hold_` ID of a credit hold the event settles. Not accepted yet: an event that sends it is refused with `invalid_request`.
    
</dd>
</dl>

<dl>
<dd>

**customer_unit:** `typing.Optional[str]` — The customer's unit the event is for: a `cu_` ID, the unit's `externalId` or an alias that points at it. It must belong to `customer`; a deleted unit is `reference_not_found`. Omit it and the event goes where `customer` lands, as on the legacy API: by `cus_` ID, to the customer; by external ID or alias, to the unit that identifier belongs to, if any (an external ID's is the customer's root). If that unit is deleted, the event is refused as if you had named it, unless it is the customer's root: a deleted root still takes the event, because the legacy API can delete a live customer's root.
    
</dd>
</dl>

<dl>
<dd>

**payload:** `typing.Optional[typing.Dict[str, typing.Any]]` — Your event data. Keys Paid writes, and `costData` and `total_cost` (costs go in `cost`), are refused with `invalid_request`: the top-level keys `_derived`, `_dims`, `_billing`, `historicalTimestamp`, `costData` and `total_cost`; `rawExternalCustomerId` and `rawExternalCustomerUnitId` inside `paid` or `paidMetadata`; and any key starting with one of these and a dot.
    
</dd>
</dl>

<dl>
<dd>

**timestamp:** `typing.Optional[dt.datetime]` — When the event occurred, as an ISO 8601 time with `Z` or an offset (`2026-12-02T10:00:00+01:00`). It is stored and returned in UTC (`2026-12-02T09:00:00.000Z`). Defaults to when Paid receives it.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.events.<a href="src/paid/events/client.py">create_batch</a>(...) -&gt; AsyncHttpResponse[EventBatch]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Records up to 500 events in one request, each with the same fields and checks as a single create. Events succeed or fail independently: `data` holds one result per event in input order, with `status` `ingested`, `duplicate` or `failed`, the event's `id` or the error (its `param` names the event, as `events[3].customer`), and `summary` counts each status. Only a body that fails validation, the rate limit, a body over 10 MB and `ingest_unavailable` refuse the whole batch; send the same batch again after an `ingest_unavailable`, and events stored the first time come back as duplicates. The `Idempotency-Key` header is checked for format only and has no replay effect: each event's `dedupeKey` is what makes a resend safe.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import CreateEventRequest, Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.events.create_batch(
    events=[
        CreateEventRequest(
            customer="cus_8HqL2v",
            dedupe_key="msg_991",
            event_name="chat_message",
            product="prod_4Vn1Rq",
        )
    ],
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**events:** `typing.Sequence[CreateEventRequest]` — Up to 500 events, each with the same fields as a single create.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.events.<a href="src/paid/events/client.py">list_lineages</a>(...) -&gt; AsyncPager[EventLineage, ListLineagesEventsResponse]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Lists where events went in billing, latest received first, each in the same shape as an event's lineage. Filter by `customer`, `invoice`, `invoiceLine`, `usageLine`, `eventName` or `status`; without one of the first five, set a `timestamp` window of at most 92 days; with one, `timestamp[lt]` can be at most 10 years after `timestamp[gte]` and at most 10 years from now. When held transparency is enabled, the default list excludes waiting and outdated holds, including broad `status=notCounted` reads. Select waiting holds with `status=notCounted&outcome=held`, or outdated holds with `status=notCounted&outcome=outdated`. Pass `include=summary` for counts over every selected event, including not-counted events by reason; with `usageLine` as well, the summary explains that usage line. The `timestamp` window is of event timestamps, from 2026-08-05: an event received since then with an earlier `timestamp` is only retrieved by its ID.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.events.list_lineages()
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page. Omit it for the first page.
    
</dd>
</dl>

<dl>
<dd>

**customer:** `typing.Optional[str]` — Only this customer's events: its `cus_` ID, your `externalId`, or one of its aliases.
    
</dd>
</dl>

<dl>
<dd>

**event_name:** `typing.Optional[str]` — The event's name, such as `ticket.closed`.
    
</dd>
</dl>

<dl>
<dd>

**expand:** `typing.Optional[
    typing.Union[
        ListLineagesEventsRequestExpandItem,
        typing.Sequence[ListLineagesEventsRequestExpandItem],
    ]
]` — References to return as full objects instead of IDs. Repeat it for several, up to 4. A reference that cannot be read with this key stays an ID.
    
</dd>
</dl>

<dl>
<dd>

**include:** `typing.Optional[ListLineagesEventsRequestInclude]` — Pass `summary` to add `summary`, counts over every event the filters select, not only this page.
    
</dd>
</dl>

<dl>
<dd>

**invoice:** `typing.Optional[str]` — Only events counted on this invoice, by its `inv_` ID.
    
</dd>
</dl>

<dl>
<dd>

**invoice_line:** `typing.Optional[str]` — Only events counted on this invoice line, by its `invl_` ID.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**outcome:** `typing.Optional[ListLineagesEventsRequestOutcome]` — With `status=notCounted`, only events not counted for this reason, as `notCounted.type` gives it, voided events left out. `held` selects waiting holds; `outdated` selects holds recorded as outdated and requires held transparency to be enabled. Other or omitted outcomes select ordinary usage when enabled. More values may be added.
    
</dd>
</dl>

<dl>
<dd>

**status:** `typing.Optional[ListLineagesEventsRequestStatus]` — Only events with this lineage `status`, or with `voided`, only voided events. With held transparency enabled, omitted status and broad `notCounted` select ordinary non-held usage; only an explicit held or outdated outcome selects holds. `invoice`, `invoiceLine` and `usageLine` select counted events only.
    
</dd>
</dl>

<dl>
<dd>

**timestamp_gte:** `typing.Optional[dt.datetime]` — Inclusive start of the window of event `timestamp`s, no earlier than 2026-08-05. Required with `timestamp[lt]` unless `customer`, `invoice`, `invoiceLine`, `usageLine` or `eventName` is set, and at most 92 days before it. Without it the window starts on 2026-08-05, or 10 years before `timestamp[lt]` (or now) when that is later.
    
</dd>
</dl>

<dl>
<dd>

**timestamp_lt:** `typing.Optional[dt.datetime]` — Exclusive end of the window of event `timestamp`s. When `customer`, `invoice`, `invoiceLine`, `usageLine` or `eventName` is set, at most 10 years after `timestamp[gte]` and at most 10 years from now; past either, the list is 400 `query_too_large`. Without it, `timestamp` has no upper bound, and the list stops at the events Paid had received when the first page was requested.
    
</dd>
</dl>

<dl>
<dd>

**usage_line:** `typing.Optional[str]` — Only events counted on this usage line, by the `ul_` ID an event's lineage returns in `usage`. With include=summary, summary.usageLine explains the line. Stored ul_ IDs are valid once the org’s usage line identity backfill is complete.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.events.<a href="src/paid/events/client.py">retrieve</a>(...) -&gt; AsyncHttpResponse[Event]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Returns one event by its `evt_` ID. An event is readable shortly after it's created, usually within seconds; until then it's `resource_missing`. A voided event is returned, with `voidedAt` set to when it was voided.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.events.retrieve(
    event="event",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**event:** `str` — A Paid ID, external ID or resource key, as supported by the referenced resource.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.events.<a href="src/paid/events/client.py">retrieve_lineage</a>(...) -&gt; AsyncHttpResponse[EventLineage]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Returns where one event went in billing: the usage lines it counted on and what it added to each, the invoice and invoice line that bill them, and the credits it spent. `expand=usage.invoice` returns each invoice, draft or issued, in place of its ID. When it counted on no line, `notCounted` says why. Lineage covers events received from 2026-08-05. `{event}` takes the event's `evt_` ID. With held transparency enabled, a known held or outdated event is retrieved directly, without a view selector; its stored customer can be null.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.events.retrieve_lineage(
    event="event",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**event:** `str` — A Paid ID, external ID or resource key, as supported by the referenced resource.
    
</dd>
</dl>

<dl>
<dd>

**expand:** `typing.Optional[
    typing.Union[
        RetrieveLineageEventsRequestExpandItem,
        typing.Sequence[RetrieveLineageEventsRequestExpandItem],
    ]
]` — References to return as full objects instead of IDs. Repeat it for several, up to 4. A reference that cannot be read with this key stays an ID.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

## CreditNotes
<details><summary><code>client.credit_notes.<a href="src/paid/credit_notes/client.py">list</a>(...) -&gt; AsyncPager[CreditNote, CreditNoteList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Returns the account's credit notes, newest first, each with its lines. Filter by `customer`, `invoice`, `order`, `adjustment` or `status`. An unknown `customer`, `invoice`, `order` or `adjustment` is 400 `reference_not_found`. Every amount is an integer in minor units of the credit note's `currency` (cents for `usd`).
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.credit_notes.list(
    customer="cus_W4bT3c",
)
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**adjustment:** `typing.Optional[str]` — Only credit notes with a line carrying this `adj_` adjustment's money.
    
</dd>
</dl>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page. Omit it for the first page.
    
</dd>
</dl>

<dl>
<dd>

**customer:** `typing.Optional[str]` — Only this customer's credit notes: its `cus_` ID, your `externalId`, or one of its aliases.
    
</dd>
</dl>

<dl>
<dd>

**invoice:** `typing.Optional[str]` — Only credit notes issued against this `inv_` invoice. Credit applied to it from credit notes issued elsewhere (a negative invoice's, or customer credit applied when it was posted) isn't matched, so these can add up to less than the invoice's `amounts.credited`.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**order:** `typing.Optional[str]` — Only this `ord_` order's credit notes.
    
</dd>
</dl>

<dl>
<dd>

**status:** `typing.Optional[ListCreditNotesRequestStatus]` — `issued` from the moment it is created: a credit note has no drafts. `voided` once voided, which is final. Expect new values.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.credit_notes.<a href="src/paid/credit_notes/client.py">retrieve</a>(...) -&gt; AsyncHttpResponse[CreditNote]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Returns one credit note and its lines by its `cn_` ID. Another account's credit note is 404 `resource_missing`, as an unknown one is. Every amount is an integer in minor units of the credit note's `currency` (cents for `usd`).
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.credit_notes.retrieve(
    credit_note="creditNote",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**credit_note:** `str` — The credit note's `cn_` ID.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

## PaymentAllocations
<details><summary><code>client.payment_allocations.<a href="src/paid/payment_allocations/client.py">list</a>(...) -&gt; AsyncPager[PaymentAllocation, PaymentAllocationList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Lists where one payment went (`payment`) or what paid one invoice (`invoice`), newest first, voided allocations included.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.payment_allocations.list()
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page. Omit it for the first page.
    
</dd>
</dl>

<dl>
<dd>

**expand:** `typing.Optional[
    typing.Union[
        ListPaymentAllocationsRequestExpandItem,
        typing.Sequence[ListPaymentAllocationsRequestExpandItem],
    ]
]` — References to return as full objects instead of IDs. Repeat it for several, up to 4. A reference that cannot be read with this key stays an ID.
    
</dd>
</dl>

<dl>
<dd>

**invoice:** `typing.Optional[str]` — What paid this `inv_`. Send exactly one of `payment` and `invoice`.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**payment:** `typing.Optional[str]` — Where this `pay_` went. Send exactly one of `payment` and `invoice`.
    
</dd>
</dl>

<dl>
<dd>

**status:** `typing.Optional[ListPaymentAllocationsRequestStatus]` — `active` while the money is applied to the invoice, `voided` once `void` reverses it, which is final. Expect new values.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.payment_allocations.<a href="src/paid/payment_allocations/client.py">create</a>(...) -&gt; AsyncHttpResponse[PaymentAllocation]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Applies a succeeded payment to a finalized or written-off (`uncollectible`) invoice of the same customer, in the payment's currency. Leave out `amount` to pay what the invoice still owes, up to what's left of the payment. Paid spreads it across the invoice's open lines, and an invoice paid in full becomes `paid`; a written-off one paid in full is `finalized` again.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.payment_allocations.create(
    invoice="inv_3Sa90Kd",
    payment="pay_7Lq2Xn",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**invoice:** `str` — The `inv_` to pay. It must be finalized or written off (`uncollectible`).
    
</dd>
</dl>

<dl>
<dd>

**payment:** `str` — The `pay_` to apply. It must have succeeded.
    
</dd>
</dl>

<dl>
<dd>

**amount:** `typing.Optional[int]` — Minor units of the payment's currency. Leave it out to pay what the invoice still owes, up to what's left of the payment.
    
</dd>
</dl>

<dl>
<dd>

**metadata:** `typing.Optional[typing.Dict[str, str]]` — String key-value pairs of your own, up to 500 characters per value. Always updatable.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.payment_allocations.<a href="src/paid/payment_allocations/client.py">retrieve</a>(...) -&gt; AsyncHttpResponse[PaymentAllocation]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Returns one payment allocation, active or voided. `{paymentAllocation}` takes the allocation's `palloc_` ID.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.payment_allocations.retrieve(
    payment_allocation="paymentAllocation",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**payment_allocation:** `str` — The payment allocation's `palloc_` ID.
    
</dd>
</dl>

<dl>
<dd>

**expand:** `typing.Optional[
    typing.Union[
        RetrievePaymentAllocationsRequestExpandItem,
        typing.Sequence[RetrievePaymentAllocationsRequestExpandItem],
    ]
]` — References to return as full objects instead of IDs. Repeat it for several, up to 4. A reference that cannot be read with this key stays an ID.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.payment_allocations.<a href="src/paid/payment_allocations/client.py">update</a>(...) -&gt; AsyncHttpResponse[PaymentAllocation]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Changes `metadata`, the only field that can change. To move money, void the allocation and allocate again. `{paymentAllocation}` takes the allocation's `palloc_` ID.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.payment_allocations.update(
    payment_allocation="paymentAllocation",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**payment_allocation:** `str` — The payment allocation's `palloc_` ID.
    
</dd>
</dl>

<dl>
<dd>

**metadata:** `typing.Optional[typing.Dict[str, str]]` — String key-value pairs of your own, up to 500 characters per value. Always updatable.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.payment_allocations.<a href="src/paid/payment_allocations/client.py">void</a>(...) -&gt; AsyncHttpResponse[PaymentAllocation]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Reverses all of it: the invoice owes it again and the payment has it to apply elsewhere. Credit grants an invoice's payment already triggered stay. `{paymentAllocation}` takes the allocation's `palloc_` ID.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.payment_allocations.void(
    payment_allocation="paymentAllocation",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**payment_allocation:** `str` — The payment allocation's `palloc_` ID.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

## PaymentMethodSetups
<details><summary><code>client.payment_method_setups.<a href="src/paid/payment_method_setups/client.py">create</a>(...) -&gt; AsyncHttpResponse[PaymentMethodSetup]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Starts adding a new card to a customer. Without `processor`, it returns `requiresPaymentMethod` and the `useProcessorSdk` details the browser needs to collect and confirm the card. With `processor`, Paid confirms the card the browser already collected: the setup comes back `succeeded` with its `paymentMethod`, `requiresAction` with a `nextAction` for 3-D Secure, or `failed` with `lastError`.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.payment_method_setups.create(
    customer="cus_W4bT3c",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**customer:** `str` — The customer to add the card to: its `cus_` ID, your `externalId`, or one of its aliases.
    
</dd>
</dl>

<dl>
<dd>

**metadata:** `typing.Optional[typing.Dict[str, str]]` — String key-value pairs of your own, up to 500 characters per value. Always updatable.
    
</dd>
</dl>

<dl>
<dd>

**processor:** `typing.Optional[PaymentMethodSetupProcessorInput]` 
    
</dd>
</dl>

<dl>
<dd>

**return_url:** `typing.Optional[str]` — Where the buyer comes back to if a card's 3-D Secure step redirects. Optional: without it, 3-D Secure runs in the page through `nextAction.useProcessorSdk`.
    
</dd>
</dl>

<dl>
<dd>

**type:** `typing.Optional[CreatePaymentMethodSetupRequestType]` — What to collect. Defaults to `card`. A `usBankAccount` is linked in the processor's form, instantly or by two microdeposits, and needs the account to accept ACH debits (`payment_method_type_not_enabled` otherwise).
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.payment_method_setups.<a href="src/paid/payment_method_setups/client.py">retrieve</a>(...) -&gt; AsyncHttpResponse[PaymentMethodSetup]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Returns the setup as the processor reports it now, e.g. after the buyer comes back to `returnUrl`. `{paymentMethodSetup}` takes the setup's `pmset_` ID.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.payment_method_setups.retrieve(
    payment_method_setup="paymentMethodSetup",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**payment_method_setup:** `str` — The setup's `pmset_` ID.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.payment_method_setups.<a href="src/paid/payment_method_setups/client.py">cancel</a>(...) -&gt; AsyncHttpResponse[PaymentMethodSetup]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Cancels a setup still waiting on the buyer (`requiresPaymentMethod` or `requiresAction`), so its client secret can't be used. Fails with `status_conflict` from any other status. `{paymentMethodSetup}` takes the setup's `pmset_` ID.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.payment_method_setups.cancel(
    payment_method_setup="paymentMethodSetup",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**payment_method_setup:** `str` — The setup's `pmset_` ID.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

## PaymentMethods
<details><summary><code>client.payment_methods.<a href="src/paid/payment_methods/client.py">list</a>(...) -&gt; AsyncPager[PaymentMethod, PaymentMethodList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Lists a customer's payment methods, newest first. Archived ones are left out unless `includeArchived` is `true`.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.payment_methods.list(
    customer="cus_W4bT3c",
)
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**customer:** `str` — The customer whose payment methods to list: its `cus_` ID, your `externalId`, or one of its aliases.
    
</dd>
</dl>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page. Omit it for the first page.
    
</dd>
</dl>

<dl>
<dd>

**include_archived:** `typing.Optional[ListPaymentMethodsRequestIncludeArchived]` — Pass `true` to include archived objects.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**type:** `typing.Optional[ListPaymentMethodsRequestType]` — The kind of payment method, and the name of the sub-object that describes it. Expect new values.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.payment_methods.<a href="src/paid/payment_methods/client.py">create</a>(...) -&gt; AsyncHttpResponse[PaymentMethod]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Adds a payment method that needs no buyer step: a card already attached to the customer at the processor (`type: card`), or a dedicated bank transfer account (`type: bankTransfer`), which returns the existing account for that currency with a 200 if there is one, un-archiving it if needed. Bank transfer accounts are in early access: an account without them gets 403 `feature_not_enabled` with `param: "type"` (500 `api_error` when Paid can't check), before the customer is looked up. To collect a new card, create a payment method setup.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import (
    CreatePaymentMethodRequest_Card,
    CreatePaymentMethodRequestCardCard,
    CreatePaymentMethodRequestCardCardProcessor,
    Paid,
)

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.payment_methods.create(
    request=CreatePaymentMethodRequest_Card(
        card=CreatePaymentMethodRequestCardCard(
            processor=CreatePaymentMethodRequestCardCardProcessor(
                id="pm_1QxR2a",
                type="stripe",
            ),
        ),
        customer="cus_W4bT3c",
    ),
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**request:** `CreatePaymentMethodRequest` 
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.payment_methods.<a href="src/paid/payment_methods/client.py">retrieve</a>(...) -&gt; AsyncHttpResponse[PaymentMethod]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Returns one payment method, archived or not. `{paymentMethod}` takes the payment method's `pm_` ID.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.payment_methods.retrieve(
    payment_method="paymentMethod",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**payment_method:** `str` — The payment method's `pm_` ID.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.payment_methods.<a href="src/paid/payment_methods/client.py">archive</a>(...) -&gt; AsyncHttpResponse[PaymentMethod]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Withdraws the instruction: a card is detached at the processor so it can't be charged again, and a bank transfer account leaves new invoices but keeps receiving transfers. It stays readable, so past payments still resolve it. Archiving the default moves it to the newest remaining card, otherwise the newest bank transfer account. `{paymentMethod}` takes the payment method's `pm_` ID.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.payment_methods.archive(
    payment_method="paymentMethod",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**payment_method:** `str` — The payment method's `pm_` ID.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

## payments
<details><summary><code>client.payments.<a href="src/paid/payments/client.py">list</a>(...) -&gt; AsyncPager[Payment, PaymentList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Lists payments, newest first by when they were recorded. Filter on `receivedAt` for when the money arrived. What paid an invoice is the payment allocations list.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.payments.list(
    customer="cus_W4bT3c",
)
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**amount_unallocated_gt:** `typing.Optional[int]` — More than this left to apply. `0` finds every payment with money left.
    
</dd>
</dl>

<dl>
<dd>

**amount_unallocated_gte:** `typing.Optional[int]` — At least this left to apply.
    
</dd>
</dl>

<dl>
<dd>

**amount_unallocated_lt:** `typing.Optional[int]` — Less than this left to apply.
    
</dd>
</dl>

<dl>
<dd>

**amount_unallocated_lte:** `typing.Optional[int]` — At most this left to apply.
    
</dd>
</dl>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page. Omit it for the first page.
    
</dd>
</dl>

<dl>
<dd>

**customer:** `typing.Optional[str]` — Only this customer's payments: its `cus_` ID, your `externalId`, or one of its aliases.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**payment_method:** `typing.Optional[str]` — Only payments made with this `pm_` payment method.
    
</dd>
</dl>

<dl>
<dd>

**payment_method_type:** `typing.Optional[ListPaymentsRequestPaymentMethodType]` — How the money moved, in the same values as a payment method's `type` (`card`, `bankTransfer`; an ACH credit and a wire are both `bankTransfer`), plus `check`, `cash` and `other`, which only recorded payments have. Expect new values.
    
</dd>
</dl>

<dl>
<dd>

**received_at_gte:** `typing.Optional[dt.datetime]` — Received at or after this time.
    
</dd>
</dl>

<dl>
<dd>

**received_at_lt:** `typing.Optional[dt.datetime]` — Received before this time.
    
</dd>
</dl>

<dl>
<dd>

**status:** `typing.Optional[ListPaymentsRequestStatus]` — `processing` while the processor works on a charge, `requiresAction` while the buyer owes a 3-D Secure step, `succeeded` once the money is in, `failed` when a charge didn't go through, `voided` once a recorded payment is voided. `failed` and `voided` are final. Expect new values.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.payments.<a href="src/paid/payments/client.py">create</a>(...) -&gt; AsyncHttpResponse[Payment]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Records a payment received outside Paid, such as a wire or a check, as `succeeded`. `allocations` applies it to invoices in the same call, all or nothing. Payments through Paid's processor are created by Paid.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.payments.create(
    amount=1800000,
    currency="usd",
    customer="cus_W4bT3c",
    payment_method_type="card",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**amount:** `int` — What was paid, in minor units of `currency`.
    
</dd>
</dl>

<dl>
<dd>

**currency:** `str` — Lowercase ISO 4217 currency code, e.g. `usd`. One of your account's active currencies, or one the customer has an unpaid invoice in (finalized or written off, unpaid or partly paid), even if it is inactive or no longer on your account's list. The invoices of every customer under the same top-level parent count, as they do for `allocations`.
    
</dd>
</dl>

<dl>
<dd>

**customer:** `str` — The customer who paid: its `cus_` ID, your `externalId`, or one of its aliases.
    
</dd>
</dl>

<dl>
<dd>

**payment_method_type:** `CreatePaymentRequestPaymentMethodType` — How the money moved, in the same values as a payment method's `type` (`card`, `bankTransfer`; an ACH credit and a wire are both `bankTransfer`), plus `check`, `cash` and `other`, which only recorded payments have. Expect new values.
    
</dd>
</dl>

<dl>
<dd>

**allocations:** `typing.Optional[typing.Sequence[PaymentAllocationInput]]` — Invoices to apply the payment to, up to 50, in order. All or nothing: if one is refused, nothing is recorded.
    
</dd>
</dl>

<dl>
<dd>

**metadata:** `typing.Optional[typing.Dict[str, str]]` — String key-value pairs of your own, up to 500 characters per value. Always updatable.
    
</dd>
</dl>

<dl>
<dd>

**received_at:** `typing.Optional[dt.datetime]` — When the money arrived. Defaults to now; can't be in the future.
    
</dd>
</dl>

<dl>
<dd>

**reference:** `typing.Optional[str]` — A check number, wire reference or remittance note, up to 255 characters.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.payments.<a href="src/paid/payments/client.py">retrieve</a>(...) -&gt; AsyncHttpResponse[Payment]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Returns one payment. `{payment}` takes the payment's `pay_` ID.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.payments.retrieve(
    payment="payment",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**payment:** `str` — The payment's `pay_` ID.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.payments.<a href="src/paid/payments/client.py">update</a>(...) -&gt; AsyncHttpResponse[Payment]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Changes `reference` and `metadata` on any payment, and `receivedAt` on a recorded one. `{payment}` takes the payment's `pay_` ID.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.payments.update(
    payment="payment",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**payment:** `str` — The payment's `pay_` ID.
    
</dd>
</dl>

<dl>
<dd>

**metadata:** `typing.Optional[typing.Dict[str, str]]` — String key-value pairs of your own, up to 500 characters per value. Always updatable.
    
</dd>
</dl>

<dl>
<dd>

**received_at:** `typing.Optional[dt.datetime]` — When the money arrived. Only on a recorded payment; can't be in the future.
    
</dd>
</dl>

<dl>
<dd>

**reference:** `typing.Optional[str]` — A new reference, or `null` to clear it.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.payments.<a href="src/paid/payments/client.py">void</a>(...) -&gt; AsyncHttpResponse[Payment]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Voids every allocation of a recorded payment, then the payment: its invoices owe what they did before it. Only a succeeded payment you recorded (`processor` is `null`); one through the processor is refunded there. `{payment}` takes the payment's `pay_` ID.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.payments.void(
    payment="payment",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**payment:** `str` — The payment's `pay_` ID.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

## workflows
<details><summary><code>client.workflows.<a href="src/paid/workflows/client.py">list_event_displays</a>(...) -&gt; AsyncPager[EventDisplay, EventDisplayList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Private beta: your account must be enrolled by Paid, and each request sends `Paid-Beta: event_displays=v1`.

Lists the event displays of the account, newest first: one for each event name that has one.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.workflows.list_event_displays()
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page. Omit it for the first page.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.workflows.<a href="src/paid/workflows/client.py">create_event_display</a>(...) -&gt; AsyncHttpResponse[EventDisplay]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Private beta: your account must be enrolled by Paid, and each request sends `Paid-Beta: event_displays=v1`.

Creates the event display of an event name: how Paid shows its events. An event name has one event display at most: when it has one, the create is refused with `resource_exists`; update that event display instead.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import EventDisplayFieldRequest, Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.workflows.create_event_display(
    event_name="meeting_booked",
    fields=[
        EventDisplayFieldRequest(
            key="attendee_name",
            label="Attendee",
            type="text",
        )
    ],
    name="Meeting booked",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**event_name:** `str` — The event name this event display describes, such as `meeting_booked`: the `eventName` of `/v1/events`. One event display per event name: it is the event display's key, and it never changes.
    
</dd>
</dl>

<dl>
<dd>

**fields:** `typing.Sequence[EventDisplayFieldRequest]` — The payload fields of the event to show, in the order to show them. At most 100 fields. At most one field has `display: title`, and an event display with a field that is shown needs one.
    
</dd>
</dl>

<dl>
<dd>

**name:** `str` — How a reader names the event, such as `Meeting booked`. It replaces the event name wherever the event is shown.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.workflows.<a href="src/paid/workflows/client.py">retrieve_event_display</a>(...) -&gt; AsyncHttpResponse[EventDisplay]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Private beta: your account must be enrolled by Paid, and each request sends `Paid-Beta: event_displays=v1`.

Returns the event display of one event name. `{eventDisplay}` takes the event display's `evd_` ID or its event name.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.workflows.retrieve_event_display(
    event_display="meeting_booked",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**event_display:** `str` — The event display's `evd_` ID, or its event name. An `evd_` ID is looked up first, then the event name.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.workflows.<a href="src/paid/workflows/client.py">delete_event_display</a>(...) -&gt; AsyncHttpResponse[DeletedResource]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Private beta: your account must be enrolled by Paid, and each request sends `Paid-Beta: event_displays=v1`.

Deletes the event display of one event name: a workflow run shows its events with the default event display again: the event name in human case, and the payload fields that recent events carried. Events already received are kept. `{eventDisplay}` takes the event display's `evd_` ID or its event name.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.workflows.delete_event_display(
    event_display="meeting_booked",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**event_display:** `str` — The event display's `evd_` ID, or its event name. An `evd_` ID is looked up first, then the event name.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.workflows.<a href="src/paid/workflows/client.py">update_event_display</a>(...) -&gt; AsyncHttpResponse[EventDisplay]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Private beta: your account must be enrolled by Paid, and each request sends `Paid-Beta: event_displays=v1`.

Changes only the parts sent: `name`, or `fields`, which replaces the fields whole. An update never creates an event display: an event name with no event display, or an event display deleted or replaced since it was read, is refused with `resource_missing`. With `expectedUpdatedAt`, the update is refused with `conflict` when the event display changed since you read it. An update that changes nothing writes nothing. `{eventDisplay}` takes the event display's `evd_` ID or its event name.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.workflows.update_event_display(
    event_display="meeting_booked",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**event_display:** `str` — The event display's `evd_` ID, or its event name. An `evd_` ID is looked up first, then the event name.
    
</dd>
</dl>

<dl>
<dd>

**expected_updated_at:** `typing.Optional[dt.datetime]` — The `updatedAt` of the event display that you read. When the event display changed since then, the update is refused with `conflict`. Leave it out to update the event display whatever it is now.
    
</dd>
</dl>

<dl>
<dd>

**fields:** `typing.Optional[typing.Sequence[EventDisplayFieldRequest]]` — The payload fields of the event to show, in the order to show them. At most 100 fields. At most one field has `display: title`, and an event display with a field that is shown needs one. Sent, it replaces the stored fields whole: a field left out is removed.
    
</dd>
</dl>

<dl>
<dd>

**name:** `typing.Optional[str]` — How a reader names the event, such as `Meeting booked`. It replaces the event name wherever the event is shown.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

## migrations
<details><summary><code>client.migrations.<a href="src/paid/migrations/client.py">list</a>(...) -&gt; AsyncPager[Migration, MigrationList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Lists migrations, newest first.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.migrations.list()
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page. Omit it for the first page.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**status:** `typing.Optional[ListMigrationsRequestStatus]` — Only migrations with this status.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.migrations.<a href="src/paid/migrations/client.py">create</a>(...) -&gt; AsyncHttpResponse[Migration]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Creates a draft migration. Nothing is binding until you commit it.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import (
    MigrationOrderSelectionInput,
    MigrationOrderTargetInput_Orders,
    MigrationPricing_RateCard,
    MigrationTiming_Immediate,
    Paid,
)

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.migrations.create(
    orders=MigrationOrderSelectionInput(
        include=[
            MigrationOrderTargetInput_Orders(
                orders=["ord_5Kp2Wz"],
            )
        ],
    ),
    pricing=MigrationPricing_RateCard(
        rate_card="api_list_prices",
    ),
    timing=MigrationTiming_Immediate(),
    to_version=2,
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**orders:** `MigrationOrderSelectionInput` 
    
</dd>
</dl>

<dl>
<dd>

**pricing:** `MigrationPricing` 
    
</dd>
</dl>

<dl>
<dd>

**timing:** `MigrationTiming` 
    
</dd>
</dl>

<dl>
<dd>

**to_version:** `int` — The version of `pricing` that orders move to. Every selected order is on an earlier version; a migration only goes forward.
    
</dd>
</dl>

<dl>
<dd>

**choices:** `typing.Optional[typing.Sequence[MigrationChoiceInput]]` — Up to 1000 keep or drop choices for negotiated pricing entries. Commit needs a choice for every entry of every selected order, from a default or for the order. An update replaces the whole list.
    
</dd>
</dl>

<dl>
<dd>

**deal_collisions:** `typing.Optional[CreateMigrationRequestDealCollisions]` — How to handle negotiated prices that collide on the target version. The flag setting asks you which entry to keep for each order. More values may be added.
    
</dd>
</dl>

<dl>
<dd>

**invoice_timing:** `typing.Optional[CreateMigrationRequestInvoiceTiming]` — How a move partway through a billing period is billed. `nextScheduledInvoice`: the charges before and after the move go on the order's next scheduled invoice, so the customer gets one invoice for the period. `atChange`: Paid invoices the charges up to the move when the order moves; not built yet, it is refused with 400 `invalid_request`. A move at the start of a billing period bills the same either way. More values may be added.
    
</dd>
</dl>

<dl>
<dd>

**metadata:** `typing.Optional[typing.Dict[str, str]]` — String key-value pairs of your own, up to 500 characters per value. Always updatable.
    
</dd>
</dl>

<dl>
<dd>

**name:** `typing.Optional[str]` — An internal label for the migration. Your customers never see it.
    
</dd>
</dl>

<dl>
<dd>

**order_timings:** `typing.Optional[typing.Sequence[MigrationOrderTimingInput]]` — Up to 1000 timings for single orders, in place of `timing`. An update replaces the whole list.
    
</dd>
</dl>

<dl>
<dd>

**rate_map:** `typing.Optional[typing.Sequence[MigrationRateMapLine]]` — Where kept negotiated pricing carries across rate versions. A rate still present under the same key carries to itself unless explicitly mapped. Each source can appear once. An update replaces the whole list.
    
</dd>
</dl>

<dl>
<dd>

**skip_blocked:** `typing.Optional[bool]` — Whether orders that can't move with their timing are left on their version, each listed with its reason, instead of needing an `orderTimings` entry or an exclusion. Defaults to `false`.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.migrations.<a href="src/paid/migrations/client.py">retrieve</a>(...) -&gt; AsyncHttpResponse[Migration]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Returns one migration, whatever its status.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.migrations.retrieve(
    migration="mig_4Rt8Vn",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**migration:** `str` — The migration's `mig_` ID.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.migrations.<a href="src/paid/migrations/client.py">delete</a>(...) -&gt; AsyncHttpResponse[DeletedResource]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Discards a draft migration. Only a draft can be deleted; a committed one is cancelled instead.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.migrations.delete(
    migration="mig_4Rt8Vn",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**migration:** `str` — The migration's `mig_` ID.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.migrations.<a href="src/paid/migrations/client.py">update</a>(...) -&gt; AsyncHttpResponse[Migration]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Edits a draft migration, including when it takes effect, and adds a revision. Fields you leave out are kept. Only a draft can be updated.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.migrations.update(
    migration="mig_4Rt8Vn",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**migration:** `str` — The migration's `mig_` ID.
    
</dd>
</dl>

<dl>
<dd>

**choices:** `typing.Optional[typing.Sequence[MigrationChoiceInput]]` — Up to 1000 keep or drop choices for negotiated pricing entries. Commit needs a choice for every entry of every selected order, from a default or for the order. An update replaces the whole list.
    
</dd>
</dl>

<dl>
<dd>

**deal_collisions:** `typing.Optional[UpdateMigrationRequestDealCollisions]` — How to handle negotiated prices that collide on the target version. The flag setting asks you which entry to keep for each order. More values may be added.
    
</dd>
</dl>

<dl>
<dd>

**invoice_timing:** `typing.Optional[UpdateMigrationRequestInvoiceTiming]` — How a move partway through a billing period is billed. `nextScheduledInvoice`: the charges before and after the move go on the order's next scheduled invoice, so the customer gets one invoice for the period. `atChange`: Paid invoices the charges up to the move when the order moves; not built yet, it is refused with 400 `invalid_request`. A move at the start of a billing period bills the same either way. More values may be added.
    
</dd>
</dl>

<dl>
<dd>

**metadata:** `typing.Optional[typing.Dict[str, str]]` — String key-value pairs of your own, up to 500 characters per value. Always updatable.
    
</dd>
</dl>

<dl>
<dd>

**name:** `typing.Optional[str]` — An internal label for the migration. Your customers never see it.
    
</dd>
</dl>

<dl>
<dd>

**orders:** `typing.Optional[MigrationOrderSelectionInput]` 
    
</dd>
</dl>

<dl>
<dd>

**order_timings:** `typing.Optional[typing.Sequence[MigrationOrderTimingInput]]` — Up to 1000 timings for single orders, in place of `timing`. An update replaces the whole list.
    
</dd>
</dl>

<dl>
<dd>

**pricing:** `typing.Optional[MigrationPricing]` 
    
</dd>
</dl>

<dl>
<dd>

**rate_map:** `typing.Optional[typing.Sequence[MigrationRateMapLine]]` — Where kept negotiated pricing carries across rate versions. A rate still present under the same key carries to itself unless explicitly mapped. Each source can appear once. An update replaces the whole list.
    
</dd>
</dl>

<dl>
<dd>

**skip_blocked:** `typing.Optional[bool]` — Whether orders that can't move with their timing are left on their version, each listed with its reason, instead of needing an `orderTimings` entry or an exclusion. Defaults to `false`.
    
</dd>
</dl>

<dl>
<dd>

**timing:** `typing.Optional[MigrationTiming]` 
    
</dd>
</dl>

<dl>
<dd>

**to_version:** `typing.Optional[int]` — The version of `pricing` that orders move to. Every selected order is on an earlier version; a migration only goes forward.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.migrations.<a href="src/paid/migrations/client.py">restore</a>(...) -&gt; AsyncHttpResponse[Migration]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Makes an earlier revision of a draft migration its latest revision, so an edit can be undone and redone.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.migrations.restore(
    migration="mig_4Rt8Vn",
    revision=3,
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**migration:** `str` — The migration's `mig_` ID.
    
</dd>
</dl>

<dl>
<dd>

**revision:** `int` — An earlier revision of this draft. Its content becomes a new, latest revision, so restoring is undone by restoring again.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.migrations.<a href="src/paid/migrations/client.py">preview</a>(...) -&gt; AsyncPager[MigrationPlanOrder, MigrationPreview]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Shows what committing the draft migration would do, for its latest revision. Reading it changes nothing.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.migrations.preview(
    migration="mig_4Rt8Vn",
)
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**migration:** `str` — The migration's `mig_` ID.
    
</dd>
</dl>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page. Omit it for the first page.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.migrations.<a href="src/paid/migrations/client.py">commit</a>(...) -&gt; AsyncHttpResponse[Migration]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Makes a draft migration binding. Send the revision you reviewed: the commit fails with 409 if the draft changed after it. Its status then follows from its dates.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.migrations.commit(
    migration="mig_4Rt8Vn",
    revision=3,
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**migration:** `str` — The migration's `mig_` ID.
    
</dd>
</dl>

<dl>
<dd>

**revision:** `int` — The revision you reviewed. The commit fails with 409 if the draft has a later revision, so what becomes binding is exactly what you previewed.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.migrations.<a href="src/paid/migrations/client.py">cancel</a>(...) -&gt; AsyncHttpResponse[MigrationCancelResult]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Withdraws a committed migration's moves that are not yet in effect, for the orders you list or for all of them. A move already in effect stays; only a later change can move past it. A migration of many orders withdraws its moves in the background, one order at a time: the response shows `orderCounts` as they stand when the cancel is accepted, and the order list shows each move as it is withdrawn. Listed orders with no move to withdraw are ignored and returned in `ignoredOrders`. Listing an order that is not part of the migration answers 400 `reference_not_found`, and a cancel with nothing to withdraw answers 409 `status_conflict`. While the commit is still running, a cancel answers 409 `status_conflict`: retry when it ends.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.migrations.cancel(
    migration="mig_4Rt8Vn",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**migration:** `str` — The migration's `mig_` ID.
    
</dd>
</dl>

<dl>
<dd>

**orders:** `typing.Optional[typing.Sequence[str]]` — 1 to 1000 orders whose move to cancel. Without it, every move not yet in effect is cancelled. A move already in effect stays.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.migrations.<a href="src/paid/migrations/client.py">list_orders</a>(...) -&gt; AsyncPager[MigrationOrder, MigrationOrderList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Pages through the orders a migration selected, in order ID order, each with its status and move date. Filter by `status` to follow progress: `failed` lists the orders that changed after the plan and were not moved, each with its `reason`; `skipped` lists the blocked orders left on their version. The list reads the same at any size and while a commit or cancel is still running.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.migrations.list_orders(
    migration="mig_4Rt8Vn",
)
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**migration:** `str` — The migration's `mig_` ID.
    
</dd>
</dl>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page. Omit it for the first page.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**status:** `typing.Optional[ListOrdersMigrationsRequestStatus]` — Only orders with this status.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

## metrics
<details><summary><code>client.metrics.<a href="src/paid/metrics/client.py">query</a>(...) -&gt; AsyncHttpResponse[MetricsResult]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Aggregates usage events (the `events` view) or credit movements (the `credits` view) over a window: counts, and on `credits` sums of `amount`, split by any field of the view and optionally by hour, day, week or month. Returns one result with every row and no cursor; a query that could return more than 50,000 rows (groups × periods) is refused before it runs with `invalid_request`, `param` naming what to narrow. Reads the narrowest pre-summed table that holds every grouped and filtered field (`eventName` aside), and raw events otherwise, with the window capped at 31 days, or 90 with a customer filter on a read by name; a `credits` query reads the credit ledger's copy, about a minute behind it, with no window cap; a `metadata` query folds the raw events sharing a value of the payload key `key` names into entities, with the window capped at 31 days, or 90 with a customer filter. `readFrom` says which. A read, sent as a POST because the query is a structured body: it creates nothing and is safe to retry.

Needs `Paid-Beta: metrics=v1`.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.metrics.query(
    view="events",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**view:** `str` — The view to read, by the `key` `GET /v1/metrics/views` lists: `events` (usage events), `credits` (credit spends, grants and expiry) or `metadata` (entities: one customer's events sharing a value of the payload key `key` names). More views may be added.
    
</dd>
</dl>

<dl>
<dd>

**aggregations:** `typing.Optional[typing.Sequence[MetricsAggregationInput]]` — The figures each row carries, 1 to 10, each pair once. Defaults to `[{ "aggregation": "count" }]`. On `credits`, a `sum` needs one credit currency: filter `creditCurrency` with `eq`, else `invalid_request` naming `aggregations`; or group by `creditCurrency` alone, with `groupLimit` at least the account's number of credit currencies, else `invalid_request` naming `groupLimit`.
    
</dd>
</dl>

<dl>
<dd>

**elapsed:** `typing.Optional[MetricsElapsed]` 
    
</dd>
</dl>

<dl>
<dd>

**ends_at:** `typing.Optional[dt.datetime]` — Exclusive end of the window, on a whole UTC hour and after `startsAt`. Leave it out to end at the first whole UTC hour after `asOf`, so the hour in progress is included.
    
</dd>
</dl>

<dl>
<dd>

**filters:** `typing.Optional[typing.Sequence[MetricsFilter]]` — Conditions every counted event or credit movement meets, up to 20, all of which must hold. Any field of the view can be filtered on. On `credits`, no `type` filter reads spends, grants and expiry together.
    
</dd>
</dl>

<dl>
<dd>

**granularity:** `typing.Optional[QueryMetricsRequestGranularity]` — The length of each period. Leave it out to treat the whole window as one period. With it, the window holds at most 250 periods.
    
</dd>
</dl>

<dl>
<dd>

**group_by:** `typing.Optional[typing.Sequence[str]]` — Fields to split the rows by, up to 20, each once. Any field of the view can be grouped by. Defaults to `[]`: one row per period.
    
</dd>
</dl>

<dl>
<dd>

**group_limit:** `typing.Optional[int]` — How many groups to keep, 1 to 10,000 without `granularity` and 1 to 1,000 with it (over is `invalid_request` naming `groupLimit`), ranked by `rankBy`, else by event (or movement) count, largest first, over the whole window, ties broken by the stored value. The rest fold into one remainder row per period, with `remainder: true` and every `group` value null. Defaults to 100. With `groupBy`, (`groupLimit` + 1) × periods can be at most 50,000 rows; over it is `invalid_request` naming `groupLimit`.
    
</dd>
</dl>

<dl>
<dd>

**key:** `typing.Optional[MetricsKey]` 
    
</dd>
</dl>

<dl>
<dd>

**rank_by:** `typing.Optional[MetricsRankBy]` 
    
</dd>
</dl>

<dl>
<dd>

**starts_at:** `typing.Optional[dt.datetime]` — Inclusive start of the window, on a whole UTC hour. Events count by their `timestamp`, when they happened; credit movements by when billing places them. Leave it out to start at the first hour the view holds data for the account; with `endsAt` left out too, the window is all time. The result's `window` says where it started.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.metrics.<a href="src/paid/metrics/client.py">list_views</a>(...) -&gt; AsyncPager[MetricsView, MetricsViewList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Lists what a metrics query can read, `events`, `credits` and `metadata`: each view's fields, the aggregations it supports, the field sets its pre-summed tables hold and the granularities it takes.

Needs `Paid-Beta: metrics=v1`.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.metrics.list_views()
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page. Omit it for the first page.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

## meters
<details><summary><code>client.meters.<a href="src/paid/meters/client.py">list</a>(...) -&gt; AsyncPager[Meter, MeterList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Lists meters, each at its latest version. Archived meters are left out unless `includeArchived` is `true`.

Needs `Paid-Beta: meters=v1`.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.meters.list()
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page. Omit it for the first page.
    
</dd>
</dl>

<dl>
<dd>

**include_archived:** `typing.Optional[ListMetersRequestIncludeArchived]` — Pass `true` to include archived objects.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.meters.<a href="src/paid/meters/client.py">create</a>(...) -&gt; AsyncHttpResponse[Meter]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Creates a meter at version 1. A meter turns raw events, or the derived events of an enrichment, into measures that a rate card prices. `inputs` names what the meter reads, `outputs.measures` what it calculates, and `outputs.dimensions` how every measure is split so that each value can have its own rate. A rate card names the meter by its `key`, which must be unique and cannot change.

Needs `Paid-Beta: meters=v1`.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import (
    CreateMeterOverRawEventsRequest,
    EventAggregation_Count,
    EventInput,
    EventInputs,
    EventMeasure,
    EventMeterOutputs,
    Paid,
)

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.meters.create(
    request=CreateMeterOverRawEventsRequest(
        inputs=EventInputs(
            events=[
                EventInput(
                    event_names=["requests"],
                    key="request",
                )
            ],
            type="events",
        ),
        key="requests",
        outputs=EventMeterOutputs(
            measures=[
                EventMeasure(
                    aggregation=EventAggregation_Count(),
                    key="requests",
                    unit="unit",
                )
            ],
        ),
    ),
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**request:** `CreateMeterRequest` 
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.meters.<a href="src/paid/meters/client.py">retrieve</a>(...) -&gt; AsyncHttpResponse[Meter]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Returns one meter at its latest version, archived or not. `{meter}` takes the meter's `mtr_` ID or its `key`.

Needs `Paid-Beta: meters=v1`.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.meters.retrieve(
    meter="meter",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**meter:** `str` — A Paid ID, external ID or resource key, as supported by the referenced resource.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.meters.<a href="src/paid/meters/client.py">update</a>(...) -&gt; AsyncHttpResponse[Meter]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Changes the meter's `name`, `description` or `metadata`. Only the fields sent change. An update makes no version: to change what the meter calculates, create a version. `{meter}` takes the meter's `mtr_` ID or its `key`.

Needs `Paid-Beta: meters=v1`.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.meters.update(
    meter="meter",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**meter:** `str` — A Paid ID, external ID or resource key, as supported by the referenced resource.
    
</dd>
</dl>

<dl>
<dd>

**description:** `typing.Optional[str]` — What the meter is for. Defaults to null.
    
</dd>
</dl>

<dl>
<dd>

**metadata:** `typing.Optional[typing.Dict[str, str]]` — String key-value pairs of your own, up to 500 characters per value. Always updatable.
    
</dd>
</dl>

<dl>
<dd>

**name:** `typing.Optional[str]` — A name for the meter, for people. It has no effect on what is calculated. Defaults to null.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.meters.<a href="src/paid/meters/client.py">list_versions</a>(...) -&gt; AsyncPager[Meter, MeterVersionList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Lists the meter's versions in version order, newest first. Each carries its own `createdAt`, the time that version was made. `{meter}` takes the meter's `mtr_` ID or its `key`.

Needs `Paid-Beta: meters=v1`.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.meters.list_versions(
    meter="meter",
)
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**meter:** `str` — A Paid ID, external ID or resource key, as supported by the referenced resource.
    
</dd>
</dl>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page. Omit it for the first page.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.meters.<a href="src/paid/meters/client.py">create_version</a>(...) -&gt; AsyncHttpResponse[Meter]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Creates the next version of the meter, from a whole definition (`type: "definition"`) or as a copy of an earlier version (`type: "copy"`). A version is frozen, and it names the exact enrichment version it reads: leave that version out and it reads the latest. A new version calculates from the time it is created and changes no bill until a rate card version names it. `{meter}` takes the meter's `mtr_` ID or its `key`.

Needs `Paid-Beta: meters=v1`.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import (
    CreateMeterVersionRequest_Definition,
    EventAggregation_Count,
    EventInput,
    EventInputs,
    EventMeasure,
    EventMeterOutputs,
    MeterOverRawEventsDefinition,
    Paid,
)

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.meters.create_version(
    meter="meter",
    request=CreateMeterVersionRequest_Definition(
        definition=MeterOverRawEventsDefinition(
            inputs=EventInputs(
                events=[
                    EventInput(
                        event_names=["requests"],
                        key="request",
                    )
                ],
                type="events",
            ),
            outputs=EventMeterOutputs(
                measures=[
                    EventMeasure(
                        aggregation=EventAggregation_Count(),
                        key="requests",
                        unit="unit",
                    )
                ],
            ),
        ),
    ),
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**meter:** `str` — A Paid ID, external ID or resource key, as supported by the referenced resource.
    
</dd>
</dl>

<dl>
<dd>

**request:** `CreateMeterVersionRequest` 
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.meters.<a href="src/paid/meters/client.py">retrieve_version</a>(...) -&gt; AsyncHttpResponse[Meter]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Returns the meter as it is at one version, with that version's `createdAt`. `{meter}` takes the meter's `mtr_` ID or its `key`.

Needs `Paid-Beta: meters=v1`.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.meters.retrieve_version(
    meter="meter",
    version="1",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**meter:** `str` — A Paid ID, external ID or resource key, as supported by the referenced resource.
    
</dd>
</dl>

<dl>
<dd>

**version:** `str` — The version number.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.meters.<a href="src/paid/meters/client.py">backfill_version</a>(...) -&gt; AsyncHttpResponse[Meter]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Calculates one meter version over stored events from `startsAt`. A version calculates from the time it is created; this is the only way to calculate it further back, and nothing else starts a backfill. It fails with `invalid_request`, naming `startsAt`, when `startsAt` is further back than the backfill limit, or earlier than the enrichment version it reads is backfilled from. A request whose `startsAt` the version's current backfill already covers, running or ready, answers with the version as it is and starts no work. An earlier `startsAt` replaces a ready or failed backfill, and fails with `status_conflict` while a backfill runs. After `failed`, the same `startsAt` runs again. A backfill changes no bill. `{meter}` takes the meter's `mtr_` ID or its `key`.

Needs `Paid-Beta: meters=v1`.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
import datetime

from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.meters.backfill_version(
    meter="meter",
    version="1",
    starts_at=datetime.datetime.fromisoformat(
        "2024-01-15 09:30:00+00:00",
    ),
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**meter:** `str` — A Paid ID, external ID or resource key, as supported by the referenced resource.
    
</dd>
</dl>

<dl>
<dd>

**version:** `str` — The version number.
    
</dd>
</dl>

<dl>
<dd>

**starts_at:** `dt.datetime` — The time to calculate the version back to. It can't be further back than the backfill limit, or earlier than what the version it reads is backfilled from.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.meters.<a href="src/paid/meters/client.py">archive</a>(...) -&gt; AsyncHttpResponse[Meter]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Archives the meter, which stops it calculating. It stays readable, because rate cards and invoices name it. A new rate card version cannot name an archived meter, and archiving fails with `resource_in_use` while an active rate card version names it. `{meter}` takes the meter's `mtr_` ID or its `key`.

Needs `Paid-Beta: meters=v1`.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.meters.archive(
    meter="meter",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**meter:** `str` — A Paid ID, external ID or resource key, as supported by the referenced resource.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

## RateCards
<details><summary><code>client.rate_cards.<a href="src/paid/rate_cards/client.py">list</a>(...) -&gt; AsyncPager[RateCard, RateCardList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Lists rate cards, newest first.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.rate_cards.list()
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page. Omit it for the first page.
    
</dd>
</dl>

<dl>
<dd>

**include_archived:** `typing.Optional[ListRateCardsRequestIncludeArchived]` — Pass `true` to include archived objects.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**product:** `typing.Optional[str]` — Only rate cards for this product.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.rate_cards.<a href="src/paid/rate_cards/client.py">create</a>(...) -&gt; AsyncHttpResponse[RateCard]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Creates a rate card with no versions. Its prices go in a version, which you create as a draft and commit.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid, PricedIn_Money

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.rate_cards.create(
    key="exa_api",
    name="name",
    priced_in=PricedIn_Money(
        currency="usd",
    ),
    product="prod_7Hc1Za",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**key:** `str` — The rate card's key: 1 to 64 lowercase letters, digits or underscores, unique in the account. It can't change.
    
</dd>
</dl>

<dl>
<dd>

**name:** `str` — The resource name.
    
</dd>
</dl>

<dl>
<dd>

**priced_in:** `PricedIn` 
    
</dd>
</dl>

<dl>
<dd>

**product:** `str` — The ID of the product the rate card prices.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.rate_cards.<a href="src/paid/rate_cards/client.py">retrieve</a>(...) -&gt; AsyncHttpResponse[RateCard]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Returns one rate card by its key.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.rate_cards.retrieve(
    rate_card="exa_api",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**rate_card:** `str` — The rate card's key.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.rate_cards.<a href="src/paid/rate_cards/client.py">update</a>(...) -&gt; AsyncHttpResponse[RateCard]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Renames a rate card. Prices change only through a new version. An archived rate card can't be renamed.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.rate_cards.update(
    rate_card="exa_api",
    name="name",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**rate_card:** `str` — The rate card's key.
    
</dd>
</dl>

<dl>
<dd>

**name:** `str` — The resource name.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.rate_cards.<a href="src/paid/rate_cards/client.py">archive</a>(...) -&gt; AsyncHttpResponse[RateCard]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Archives the rate card. Orders already on it keep billing through every version, including scheduled ones, but it can't go on new orders or gain versions. A rate card is never deleted. Archiving an archived rate card changes nothing.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.rate_cards.archive(
    rate_card="exa_api",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**rate_card:** `str` — The rate card's key.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.rate_cards.<a href="src/paid/rate_cards/client.py">list_versions</a>(...) -&gt; AsyncPager[RateCardVersion, RateCardVersionList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Lists the card's versions, newest first, each with its own current status. Filter on `startsAt[lte]` and `status=active` to find the version in effect at a time; that version shows its status now, which can differ from `active`.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.rate_cards.list_versions(
    rate_card="exa_api",
)
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**rate_card:** `str` — The rate card's key.
    
</dd>
</dl>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page. Omit it for the first page.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**starts_at_lte:** `typing.Optional[dt.datetime]` — Only versions that start at or before this instant. With `status=active`, it finds the version in effect then; that version shows its status now, which can be `superseded` or `scheduled`.
    
</dd>
</dl>

<dl>
<dd>

**status:** `typing.Optional[ListVersionsRateCardsRequestStatus]` — Only versions with this status. Each returned version shows its own current status, so with `startsAt[lte]` the version found can show a different status than the filter.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.rate_cards.<a href="src/paid/rate_cards/client.py">create_version</a>(...) -&gt; AsyncHttpResponse[RateCardVersion]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Creates a draft rate card version. Nothing is binding until you commit it.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.rate_cards.create_version(
    rate_card="exa_api",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**rate_card:** `str` — The rate card's key.
    
</dd>
</dl>

<dl>
<dd>

**copied_from:** `typing.Optional[int]` — A version of this card to copy into the draft. The copy is made once and holds everything but `startsAt`: its meters, rates and display name. A version is frozen, so it can't change afterwards.
    
</dd>
</dl>

<dl>
<dd>

**display_name:** `typing.Optional[str]` — What your customers see on invoices, credit notes, checkout and the portal; null uses the resource name.
    
</dd>
</dl>

<dl>
<dd>

**meters:** `typing.Optional[typing.Sequence[MeterRef]]` — The meter versions the version prices, each meter at most once. Every target's meter is listed. A later version of the card keeps every meter, at the same or a later meter version, and a later meter version keeps each priced measure's key and aggregation, and isn't priced with billing-period tiers.
    
</dd>
</dl>

<dl>
<dd>

**modifiers:** `typing.Optional[typing.Sequence[Modifier]]` — The version's modifiers.
    
</dd>
</dl>

<dl>
<dd>

**rates:** `typing.Optional[typing.Sequence[CreateRateCardVersionRequestRatesItem]]` — The version's rates.
    
</dd>
</dl>

<dl>
<dd>

**starts_at:** `typing.Optional[dt.datetime]` — When the version takes effect. Commit rejects one in the past, or equal to another version's of the card.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.rate_cards.<a href="src/paid/rate_cards/client.py">retrieve_version</a>(...) -&gt; AsyncHttpResponse[RateCardVersion]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Returns one version of a rate card, whatever its status.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.rate_cards.retrieve_version(
    rate_card="exa_api",
    version="2",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**rate_card:** `str` — The rate card's key.
    
</dd>
</dl>

<dl>
<dd>

**version:** `str` — The version number.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.rate_cards.<a href="src/paid/rate_cards/client.py">delete_version</a>(...) -&gt; AsyncHttpResponse[DeletedResource]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Discards a draft rate card version. Only a draft can be deleted; a committed one is cancelled instead.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.rate_cards.delete_version(
    rate_card="exa_api",
    version="2",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**rate_card:** `str` — The rate card's key.
    
</dd>
</dl>

<dl>
<dd>

**version:** `str` — The version number.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.rate_cards.<a href="src/paid/rate_cards/client.py">update_version</a>(...) -&gt; AsyncHttpResponse[RateCardVersion]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Edits a draft rate card version, including when it takes effect, and adds a revision. Fields you leave out are kept. Only a draft can be updated.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.rate_cards.update_version(
    rate_card="exa_api",
    version="2",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**rate_card:** `str` — The rate card's key.
    
</dd>
</dl>

<dl>
<dd>

**version:** `str` — The version number.
    
</dd>
</dl>

<dl>
<dd>

**display_name:** `typing.Optional[str]` — What your customers see on invoices, credit notes, checkout and the portal; null uses the resource name.
    
</dd>
</dl>

<dl>
<dd>

**meters:** `typing.Optional[typing.Sequence[MeterRef]]` — The meter versions the version prices, each meter at most once. Every target's meter is listed. A later version of the card keeps every meter, at the same or a later meter version, and a later meter version keeps each priced measure's key and aggregation, and isn't priced with billing-period tiers.
    
</dd>
</dl>

<dl>
<dd>

**modifiers:** `typing.Optional[typing.Sequence[Modifier]]` — The version's modifiers.
    
</dd>
</dl>

<dl>
<dd>

**rates:** `typing.Optional[typing.Sequence[UpdateRateCardVersionRequestRatesItem]]` — The version's rates.
    
</dd>
</dl>

<dl>
<dd>

**starts_at:** `typing.Optional[dt.datetime]` — When the version takes effect. Commit rejects one in the past, or equal to another version's of the card.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.rate_cards.<a href="src/paid/rate_cards/client.py">restore_version</a>(...) -&gt; AsyncHttpResponse[RateCardVersion]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Makes an earlier revision of a draft rate card version its latest revision, so an edit can be undone and redone.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.rate_cards.restore_version(
    rate_card="exa_api",
    version="2",
    revision=3,
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**rate_card:** `str` — The rate card's key.
    
</dd>
</dl>

<dl>
<dd>

**version:** `str` — The version number.
    
</dd>
</dl>

<dl>
<dd>

**revision:** `int` — An earlier revision of this draft. Its content becomes a new, latest revision, so restoring is undone by restoring again.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.rate_cards.<a href="src/paid/rate_cards/client.py">preview_version</a>(...) -&gt; AsyncPager[RateCardVersionPreviewRate, RateCardVersionPreview]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Shows what committing the draft rate card version would do, for its latest revision: each rate added, changed, unchanged or removed with its price before and after, every error that would stop the commit, and the warnings. Every rate comes on one page, and reading it changes nothing. A draft with errors still answers 200; a version that is already committed answers 409 `status_conflict`.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.rate_cards.preview_version(
    rate_card="exa_api",
    version="2",
)
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**rate_card:** `str` — The rate card's key.
    
</dd>
</dl>

<dl>
<dd>

**version:** `str` — The version number.
    
</dd>
</dl>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page. Omit it for the first page.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.rate_cards.<a href="src/paid/rate_cards/client.py">commit_version</a>(...) -&gt; AsyncHttpResponse[RateCardVersion]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Makes a draft rate card version binding. Send the revision you reviewed: the commit fails with 409 `preview_stale` if the draft changed after it. Two rates that match the same readings equally fail with 400 `ambiguous_match`. The version takes effect on its `startsAt`, which must be in the future and after every earlier version's. The version keeps every meter the earlier versions name, at the same or a later meter version (400 `invalid_request` on `meters` otherwise), and a later meter version keeps each priced measure's key and aggregation (400 `meter_measure_changed`) and isn't priced with billing-period tiers (400 `meter_version_tiered_rate`). When a priced measure has no fallback rate, the response carries a `Paid-Warning: no_fallback_rate` header.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.rate_cards.commit_version(
    rate_card="exa_api",
    version="2",
    revision=3,
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**rate_card:** `str` — The rate card's key.
    
</dd>
</dl>

<dl>
<dd>

**version:** `str` — The version number.
    
</dd>
</dl>

<dl>
<dd>

**revision:** `int` — The revision you reviewed. The commit fails with 409 if the draft has a later revision, so what becomes binding is exactly what you previewed.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.rate_cards.<a href="src/paid/rate_cards/client.py">cancel_version</a>(...) -&gt; AsyncHttpResponse[RateCardVersion]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Withdraws a committed rate card version before it takes effect. A version that an order line or a committed migration uses can't be canceled (409 `resource_in_use`, naming what uses it), and neither can one that has taken effect (409 `status_conflict`). Canceling a canceled version changes nothing.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.rate_cards.cancel_version(
    rate_card="exa_api",
    version="2",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**rate_card:** `str` — The rate card's key.
    
</dd>
</dl>

<dl>
<dd>

**version:** `str` — The version number.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.rate_cards.<a href="src/paid/rate_cards/client.py">list_backtests</a>(...) -&gt; AsyncPager[Backtest, BacktestList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Lists a draft version's backtests, newest first.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.rate_cards.list_backtests(
    rate_card="exa_api",
    version="2",
)
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**rate_card:** `str` — The rate card's key.
    
</dd>
</dl>

<dl>
<dd>

**version:** `str` — The version number.
    
</dd>
</dl>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page. Omit it for the first page.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.rate_cards.<a href="src/paid/rate_cards/client.py">create_backtest</a>(...) -&gt; AsyncHttpResponse[Backtest]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Backtests the draft version's latest revision from `startsAt`. It runs once in the background and stores its results; an edit of the draft marks it stale and never reruns it. Only one backtest runs at a time: a second create while one runs answers 409 `status_conflict`. `startsAt` can't be more than 12 months back or before what the meter versions the draft names have computed back to (400 `invalid_request`, naming `startsAt`). A draft that names a later version of a meter than the versions in effect answers 501 `not_implemented`: backtesting a new meter version is not available yet.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
import datetime

from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.rate_cards.create_backtest(
    rate_card="exa_api",
    version="2",
    starts_at=datetime.datetime.fromisoformat(
        "2024-01-15 09:30:00+00:00",
    ),
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**rate_card:** `str` — The rate card's key.
    
</dd>
</dl>

<dl>
<dd>

**version:** `str` — The version number.
    
</dd>
</dl>

<dl>
<dd>

**starts_at:** `dt.datetime` — Where the backtest starts. It can't be earlier than what the meter versions the draft names have computed back to.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.rate_cards.<a href="src/paid/rate_cards/client.py">retrieve_backtest</a>(...) -&gt; AsyncHttpResponse[Backtest]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Returns one backtest with its status, and `stale` when the draft has changed since it ran.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.rate_cards.retrieve_backtest(
    rate_card="exa_api",
    version="2",
    backtest="bt_5Tn2Wq",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**rate_card:** `str` — The rate card's key.
    
</dd>
</dl>

<dl>
<dd>

**version:** `str` — The version number.
    
</dd>
</dl>

<dl>
<dd>

**backtest:** `str` — The backtest's ID.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.rate_cards.<a href="src/paid/rate_cards/client.py">list_backtest_results</a>(...) -&gt; AsyncPager[BacktestResult, BacktestResultList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Pages through a ready backtest's stored results, one row per customer, billing period and currency, with a summary. For a rate card priced in credits a row has `type` `credits` and holds the credits billed and the credits the draft would have drawn, with the money overage next to them: the overage billed and an estimated draft overage, one figure per billing period. Each row's `negotiatedPricingNotCarried` lists the negotiated pricing entries the draft could not fully carry, with their order, key and the rates they lost. Reading them never computes again. A backtest that is still running or has failed answers 409 `status_conflict`.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.rate_cards.list_backtest_results(
    rate_card="exa_api",
    version="2",
    backtest="bt_5Tn2Wq",
)
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**rate_card:** `str` — The rate card's key.
    
</dd>
</dl>

<dl>
<dd>

**version:** `str` — The version number.
    
</dd>
</dl>

<dl>
<dd>

**backtest:** `str` — The backtest's ID.
    
</dd>
</dl>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page. Omit it for the first page.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.rate_cards.<a href="src/paid/rate_cards/client.py">list_backtest_customers</a>(...) -&gt; AsyncPager[BacktestCustomer, BacktestCustomerList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Pages through a ready backtest's stored results as one row per customer and currency, with the whole backtest's `billed`, `draft` and `difference`, the change as a percentage, and the billing period in which the customer's bill changes the most, up or down. The customer with the largest change in one period comes first. `minChangePercent` or `minChangeAmount` keeps the customers with at least one billing period that changes by that much (the credits, for a rate card priced in credits); changing it needs no new backtest. Reading never computes again. A backtest that is still running or has failed answers 409 `status_conflict`.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.rate_cards.list_backtest_customers(
    rate_card="exa_api",
    version="2",
    backtest="bt_5Tn2Wq",
    min_change_amount=100000,
    min_change_percent="10",
)
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**rate_card:** `str` — The rate card's key.
    
</dd>
</dl>

<dl>
<dd>

**version:** `str` — The version number.
    
</dd>
</dl>

<dl>
<dd>

**backtest:** `str` — The backtest's ID.
    
</dd>
</dl>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page. Omit it for the first page.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**min_change_amount:** `typing.Optional[int]` — Only customers with at least one billing period whose bill changes by this amount or more, up or down, in minor units. It is compared in the minor units of each row's own currency, so the same number is a different sum in a currency with another number of decimals. On a rate card priced in credits the amount is in whole credits and applies to the credits; the estimated overage is shown, not filtered on. Send this or `minChangePercent`, not both.
    
</dd>
</dl>

<dl>
<dd>

**min_change_percent:** `typing.Optional[str]` — Only customers with at least one billing period whose bill changes by this percentage or more, up or down: `"10"` lists a customer that rises 30% in one month and falls in the next. A period that billed nothing counts when the draft charges anything for it. On a rate card priced in credits it applies to the credits; the estimated overage is shown, not filtered on. Send this or `minChangeAmount`, not both.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.rate_cards.<a href="src/paid/rate_cards/client.py">list_unpriced_usage</a>(...) -&gt; AsyncPager[UnpricedUsage, UnpricedUsageList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Lists the usage on the rate card's orders that no rate of the version in force prices, one row for each version and set of labels (or meter and measure), with its quantity, the number of orders, and when it was first and last seen. This usage is not billed. `startsAt` and `endsAt` select billing periods: a row includes usage from every billing period that overlaps the window, and usage that arrives after its period was billed appears in the period it is billed in. `firstSeenAt` and `lastSeenAt` are when the usage happened. The window is the last 30 days by default, and no longer than 13 months (400 `invalid_request`, naming the field). Usage that no meter reads isn't listed.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
import datetime

from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.rate_cards.list_unpriced_usage(
    rate_card="exa_api",
    ends_at=datetime.datetime.fromisoformat(
        "2027-01-01 00:00:00+00:00",
    ),
    starts_at=datetime.datetime.fromisoformat(
        "2026-12-01 00:00:00+00:00",
    ),
)
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**rate_card:** `str` — The rate card's key.
    
</dd>
</dl>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page. Omit it for the first page.
    
</dd>
</dl>

<dl>
<dd>

**ends_at:** `typing.Optional[dt.datetime]` — Exclusive end of the window, after `startsAt`. Leave it out to end now.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**starts_at:** `typing.Optional[dt.datetime]` — Inclusive start of the window. The window selects billing periods: a row includes usage from every billing period that overlaps it, and usage that arrives after its period was billed appears in the period it is billed in. Leave it out to start 30 days before `endsAt`. The window can't be longer than 13 months.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.rate_cards.<a href="src/paid/rate_cards/client.py">list_unpriced_usage_orders</a>(...) -&gt; AsyncPager[UnpricedUsageOrder, UnpricedUsageOrderList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Lists the orders that sent the usage of one row of the card's usage without a price, with each order's customer, its quantity, and when it was first and last seen. Name the row by its `version`, its `labels` (one by one as `labels[type]=%22research%22`, each value the JSON value exactly as the row lists it, here the string `research`, percent-encoded) or its `meter` and `measure`, exactly as `listUnpricedUsage` returned them, and send the same `startsAt` and `endsAt`. `startsAt` and `endsAt` select billing periods: a row includes usage from every billing period that overlaps the window, and usage that arrives after its period was billed appears in the period it is billed in. The window is the last 30 days by default, and no longer than 13 months (400 `invalid_request`, naming the field). A row with no such usage in the window is an empty list.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
import datetime

from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.rate_cards.list_unpriced_usage_orders(
    rate_card="exa_api",
    version=3,
    ends_at=datetime.datetime.fromisoformat(
        "2027-01-01 00:00:00+00:00",
    ),
    measure="count",
    meter="searches",
    starts_at=datetime.datetime.fromisoformat(
        "2026-12-01 00:00:00+00:00",
    ),
)
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**rate_card:** `str` — The rate card's key.
    
</dd>
</dl>

<dl>
<dd>

**version:** `int` — The version of the rate card the group is on.
    
</dd>
</dl>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page. Omit it for the first page.
    
</dd>
</dl>

<dl>
<dd>

**ends_at:** `typing.Optional[dt.datetime]` — Exclusive end of the window, after `startsAt`. Leave it out to end now.
    
</dd>
</dl>

<dl>
<dd>

**labels:** `typing.Optional[typing.Dict[str, str]]` — The group's labels, exactly as its row lists them, one for each label, each value as a string of JSON text (percent-encoded in the URL): `labels[type]=%22research%22` (value `"research"`) for the string `research`, `labels[tier]=2` (value `"2"`) for the number 2, `labels[tier]=null` (value `"null"`) for null, `labels[meta]=%7B%22a%22%3A1%7D` (value `{"a":1}`) for an object. A string is in quotes, so `"2"` and `"\"2\""` select different groups. An object keeps the keys and values the row shows; the order of an object's keys doesn't matter. Send each name once. A group with no labels is asked for with none.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**measure:** `typing.Optional[str]` — The key of the group's measure. Send it with `meter`.
    
</dd>
</dl>

<dl>
<dd>

**meter:** `typing.Optional[str]` — The key of the group's meter, as its row lists it. Send it with `measure`, or neither.
    
</dd>
</dl>

<dl>
<dd>

**starts_at:** `typing.Optional[dt.datetime]` — Inclusive start of the window. The window selects billing periods: a row includes usage from every billing period that overlaps it, and usage that arrives after its period was billed appears in the period it is billed in. Leave it out to start 30 days before `endsAt`. The window can't be longer than 13 months.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

## RequestLogs
<details><summary><code>client.request_logs.<a href="src/paid/request_logs/client.py">list</a>(...) -&gt; AsyncPager[RequestLog, RequestLogList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

The requests the account made to the API, newest first, each with what it sent and what Paid answered. Covers the last 24 hours unless `createdAt[gte]` says otherwise, and never more than the 30 days the log keeps.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.request_logs.list(
    api_key="key_7Rm2Vd",
    error_code="resource_missing",
    operation="createCustomer",
    status=404,
)
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**api_key:** `typing.Optional[str]` — Requests made with the API key of this Paid ID.
    
</dd>
</dl>

<dl>
<dd>

**created_at_gte:** `typing.Optional[dt.datetime]` — Requests received at or after this time. Defaults to 24 hours ago; the log reaches back 30 days.
    
</dd>
</dl>

<dl>
<dd>

**created_at_lt:** `typing.Optional[dt.datetime]` — Requests received before this time.
    
</dd>
</dl>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page. Omit it for the first page.
    
</dd>
</dl>

<dl>
<dd>

**error_code:** `typing.Optional[str]` — Requests that failed with this error `code`.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` — Requests that sent this `Idempotency-Key`: the original and its replays. Searches all 30 days unless `createdAt[gte]` is set.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**method:** `typing.Optional[ListRequestLogsRequestMethod]` — Requests with this HTTP method.
    
</dd>
</dl>

<dl>
<dd>

**operation:** `typing.Optional[str]` — Requests that matched this operation.
    
</dd>
</dl>

<dl>
<dd>

**outcome:** `typing.Optional[ListRequestLogsRequestOutcome]` — `succeeded` for a status below 400, `failed` for 400 and above.
    
</dd>
</dl>

<dl>
<dd>

**status:** `typing.Optional[int]` — Requests answered with exactly this HTTP status.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.request_logs.<a href="src/paid/request_logs/client.py">retrieve</a>(...) -&gt; AsyncHttpResponse[RequestLog]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

One request by the `Request-Id` its response carried. 404 `resource_missing` once it is older than 30 days.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.request_logs.retrieve(
    request_log="requestLog",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**request_log:** `str` — The request's `req_` ID: the `Request-Id` header of its response.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

## TaxCodes
<details><summary><code>client.tax_codes.<a href="src/paid/tax_codes/client.py">list</a>(...) -&gt; AsyncPager[TaxCode, TaxCodeList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Lists the tax provider's catalog of tax codes, sorted by `code`, each with `active` saying whether it is on the account's list. Six software codes (`SW054001`, `SW054003` to `SW054007`) are on every account's list until removed. `active=true` lists only the account's own codes and does not call the provider, so it includes a code the provider has since retired; any other list reads a page of the provider's active codes, and fails with `tax_provider_unavailable` when the provider can't be reached. Search with `query`.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.tax_codes.list()
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**active:** `typing.Optional[ListTaxCodesRequestActive]` — `true` lists only the account's own codes, answered without calling the provider. `false` lists only the provider's codes the account doesn't have, so a page may hold fewer than `limit`. Omit it for the provider's whole catalog.
    
</dd>
</dl>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page. Omit it for the first page.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**provider:** `typing.Optional[ListTaxCodesRequestProvider]` — Only codes from this provider.
    
</dd>
</dl>

<dl>
<dd>

**query:** `typing.Optional[str]` — Only codes whose `code`, `name` or `description` contains this text.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.tax_codes.<a href="src/paid/tax_codes/client.py">retrieve</a>(...) -&gt; AsyncHttpResponse[TaxCode]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Returns one tax code, on the account's list or not: the account's own copy when it has the code, else the provider's active code. A code in neither is `resource_missing`. `{taxCode}` takes the tax code's `code`, spelled exactly as the provider spells it.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.tax_codes.retrieve(
    tax_code="SW054005",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**tax_code:** `str` — The tax code's `code`.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.tax_codes.<a href="src/paid/tax_codes/client.py">update</a>(...) -&gt; AsyncHttpResponse[TaxCode]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Adds the code to the account's list (`active: true`) or removes it (`active: false`). Adding a code checks it against the provider's catalog and stores the provider's name and description; it fails with `tax_provider_unavailable` when the provider can't be reached. Removing a code fails with `resource_in_use` while a price, the account's default tax code or its discount tax code uses it; the message says which, naming up to 10 products. An update that changes nothing returns the code as it is. `{taxCode}` takes the tax code's `code`, spelled exactly as the provider spells it.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.tax_codes.update(
    tax_code="SW054005",
    active=True,
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**tax_code:** `str` — The tax code's `code`.
    
</dd>
</dl>

<dl>
<dd>

**active:** `bool` — `true` adds the code to the account's list, after checking it is an active code in the provider's catalog. `false` removes it; a code that a price, the default or the discount code uses cannot be removed.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

## TaxSettings
<details><summary><code>client.tax_settings.<a href="src/paid/tax_settings/client.py">retrieve</a>() -&gt; AsyncHttpResponse[TaxSettings]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Returns the account's tax settings: whether tax is enabled, the connected provider, and the default and discount tax codes. An account that has never saved its settings gets the defaults (`SW054003` and `PD000000`, tax off) with `updatedAt: null`.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.tax_settings.retrieve()

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.tax_settings.<a href="src/paid/tax_settings/client.py">update</a>(...) -&gt; AsyncHttpResponse[TaxSettings]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Changes only the fields sent: `enabled`, `defaultTaxCode` and `discountTaxCode`. `defaultTaxCode` takes any code on the account's list, and `discountTaxCode` any code on the list or `PD000000`: a code in the provider's catalog that isn't on the list is `resource_not_active`, a code in neither is `reference_not_found`, and when the provider can't be reached to tell them apart the update fails with `tax_provider_unavailable`. Turning tax on needs the provider already connected in the dashboard, else `tax_provider_not_connected`; the API never connects one. A change applies to invoices generated afterwards. An update that changes nothing returns the settings as they are.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.tax_settings.update()

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**default_tax_code:** `typing.Optional[str]` — The tax code for a line whose price has no `taxCode` of its own, for every line of a manual invoice, and for a checkout tax estimate. Any code on the account's list (`active: true`). Defaults to `SW054003`; it can be changed but not cleared. A change applies to invoices generated afterwards, including on running orders, and never to issued ones.
    
</dd>
</dl>

<dl>
<dd>

**discount_tax_code:** `typing.Optional[str]` — The tax code for every credit line (credits and proration credits), whatever the product's code, sent to the tax provider as a negative amount that lowers the taxable total. Any code on the account's list, or the built-in `PD000000`. Defaults to `PD000000`; it can be changed but not cleared. A change applies to invoices generated afterwards, and never to issued ones.
    
</dd>
</dl>

<dl>
<dd>

**enabled:** `typing.Optional[bool]` — `true` to tax invoices generated afterwards through the connected provider, `false` to stop. Turning it on needs the provider already connected in the dashboard; without one it fails with `tax_provider_not_connected`.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

## currencies
<details><summary><code>client.currencies.<a href="src/paid/currencies/client.py">list</a>(...) -&gt; AsyncPager[Currency, CurrencyList]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Lists every currency Paid supports, by code ascending, each with whether the account has it active and whether it is the default. `active: true` lists only the account's active currencies.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
response = client.currencies.list()
for item in response:
    yield item
# alternatively, you can paginate page-by-page
for page in response.iter_pages():
    yield page

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**active:** `typing.Optional[ListCurrenciesRequestActive]` — `true` lists only the account's active currencies, `false` only the ones it doesn't have active. Omit it for every currency Paid supports.
    
</dd>
</dl>

<dl>
<dd>

**cursor:** `typing.Optional[str]` — The `nextCursor` of the previous page. Omit it for the first page.
    
</dd>
</dl>

<dl>
<dd>

**limit:** `typing.Optional[int]` — How many objects to return, 1 to 100. Defaults to 10.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.currencies.<a href="src/paid/currencies/client.py">retrieve</a>(...) -&gt; AsyncHttpResponse[Currency]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Returns one currency by its lowercase ISO 4217 code, with whether the account has it active and whether it is the default. A code that isn't a currency Paid supports is `resource_missing`.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.currencies.retrieve(
    currency="eur",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**currency:** `str` — The currency's lowercase ISO 4217 code. A code that isn't a currency Paid supports is `resource_missing`.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.currencies.<a href="src/paid/currencies/client.py">update</a>(...) -&gt; AsyncHttpResponse[Currency]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Makes a currency active or inactive on the account, or makes it the default. Activating one the account never had adds it. The default currency can't be made inactive (`resource_in_use`), and only an active currency can become the default (`resource_not_active`); send `active: true` with `default: true` to do both. The old default stays active. A change to a live account is copied to its test account. An update that changes nothing returns the currency as it is.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.currencies.update(
    currency="eur",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**currency:** `str` — The currency's lowercase ISO 4217 code. A code that isn't a currency Paid supports is `resource_missing`.
    
</dd>
</dl>

<dl>
<dd>

**active:** `typing.Optional[bool]` — `true` makes the currency active, adding it to the account if it was never there. `false` makes it inactive: orders already in it keep billing in it, and new work can't use it. The default currency can't be made inactive.
    
</dd>
</dl>

<dl>
<dd>

**default:** `typing.Optional[bool]` — `true` makes the currency the account's default, in place of the current one. It must be active, or be made active in the same request. To change the default, set it on another currency: `false` isn't accepted.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

## TestAdvances
<details><summary><code>client.test_advances.<a href="src/paid/test_advances/client.py">create</a>(...) -&gt; AsyncHttpResponse[TestAdvance]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Bills a test-mode order up to `advanceTo`, ahead of wall time. The advance starts `pending`. Billing waits until it has processed `expectedEvents` of the order's events (billed each on one of the order's fees, or found that it matches none of them), then bills every billing period of the order that ends on or before `advanceTo`, and the advance ends `completed` with the invoices it built. If billing can't by `deadlineAt`, 15 minutes after the advance was created, it ends `incomplete`, and it ends `incomplete` at once if billing refuses it for good, such as when the order was deleted since. A live account is refused with `test_mode_required`, an `order` that isn't an `ord_` ID of the account with `reference_not_found`, a draft order with `resource_not_active`, and an `advanceTo` before today (UTC), after the day after the order's end date, or more than 24 months past the later of today and the order's earliest open billing period with `invalid_request`. Advancing to a day the order already reached bills nothing and completes.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.test_advances.create(
    advance_to="2027-02-01",
    expected_events=1200,
    order="ord_8HqL2xT",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**advance_to:** `str` — The day to advance the order to, `YYYY-MM-DD`. The advance runs to the start of this day in the account's billing timezone (UTC unless the account sets one), and bills every billing period of the order that ends by then. No earlier than today (UTC), no later than the day after the order's end date, and no more than 24 months past the later of today and the order's earliest open billing period.
    
</dd>
</dl>

<dl>
<dd>

**expected_events:** `int` — How many of the order's events billing must have processed before it bills anything: every event you have sent for this order so far, whatever its date. An event is processed once billing has either billed it on one of the order's fees or found that it matches none of the order's fees. An event billing can't tie to the order, such as one sent for another customer, is never processed, so the advance waits for it until `deadlineAt`. 0 to 1,000,000.
    
</dd>
</dl>

<dl>
<dd>

**order:** `str` — The order to advance, by its `ord_` ID. It must be active, on a test-mode account.
    
</dd>
</dl>

<dl>
<dd>

**idempotency_key:** `typing.Optional[str]` 
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

<details><summary><code>client.test_advances.<a href="src/paid/test_advances/client.py">retrieve</a>(...) -&gt; AsyncHttpResponse[TestAdvance]</code></summary>
<dl>
<dd>

#### 📝 Description

<dl>
<dd>

<dl>
<dd>

Returns one test advance by its `tadv_` ID: its `status`, how many of the order's events billing has processed and billed, and the invoices it built. Poll it until `status` is no longer `pending`. An ID of another account is `resource_missing`.
</dd>
</dl>
</dd>
</dl>

#### 🔌 Usage

<dl>
<dd>

<dl>
<dd>

```python
from paid import Paid

client = Paid(
    beta="YOUR_BETA",
    version="YOUR_VERSION",
    token="YOUR_TOKEN",
)
client.test_advances.retrieve(
    test_advance="testAdvance",
)

```
</dd>
</dl>
</dd>
</dl>

#### ⚙️ Parameters

<dl>
<dd>

<dl>
<dd>

**test_advance:** `str` — The test advance's `tadv_` ID.
    
</dd>
</dl>

<dl>
<dd>

**request_options:** `typing.Optional[RequestOptions]` — Request-specific configuration.
    
</dd>
</dl>
</dd>
</dl>


</dd>
</dl>
</details>

