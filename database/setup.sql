-- The all-time record of visitors against each robot, and a plain count of page views.
-- Paste all of it into the SQL editor of an empty Supabase project and run it. Running it again is safe.
-- Visitors can only call the three functions at the end. They cannot read or change the tables.
-- Nothing here says who somebody is: no names, no addresses, no visitor numbers, no cookies.

-- every counted match. log is what the visitor pressed, 20 times a second, so with the seed the
-- match can be played again exactly: to check the result, or to train a network later
create table if not exists public.drives (
  id bigint generated always as identity primary key,
  at timestamptz not null default now(),
  bot text not null,
  net text not null,          -- the first 8 letters of the network file's hash
  controls smallint not null, -- goes up when the key strengths change
  seed bigint not null,
  side smallint not null,
  result text not null check (result in ('win', 'draw', 'loss')), -- for the visitor
  ticks smallint not null,    -- length of the match, 60 a second
  log text not null
);
create unique index if not exists drives_once on public.drives (bot, seed, side, md5(log));
create index if not exists drives_at on public.drives (at);

create table if not exists public.drive_totals (
  bot text primary key,
  wins integer not null default 0,
  draws integer not null default 0,
  losses integer not null default 0
);

-- views per day, never per person. source is the site a visit came from
create table if not exists public.visits (
  day date not null,
  page text not null,
  source text not null,
  device text not null,
  arrivals integer not null default 0, -- views that opened the site, so roughly visits
  views integer not null default 0,
  primary key (day, page, source, device)
);

alter table public.drives enable row level security;
alter table public.drive_totals enable row level security;
alter table public.visits enable row level security;
revoke all on public.drives, public.drive_totals, public.visits from public, anon, authenticated;
grant select, delete on public.drives to service_role;
grant select on public.drive_totals, public.visits to service_role;

-- the totals follow the matches, also when a false one is deleted
create or replace function public.drives_count() returns trigger
language plpgsql security definer set search_path = '' as $$
declare
  r public.drives := coalesce(new, old);
  n integer := case tg_op when 'INSERT' then 1 else -1 end;
begin
  insert into public.drive_totals as t (bot, wins, draws, losses)
  values (r.bot, n * (r.result = 'win')::int, n * (r.result = 'draw')::int, n * (r.result = 'loss')::int)
  on conflict (bot) do update set
    wins = t.wins + excluded.wins,
    draws = t.draws + excluded.draws,
    losses = t.losses + excluded.losses;
  return null;
end $$;
drop trigger if exists drives_count on public.drives;
create trigger drives_count after insert or delete on public.drives
  for each row execute function public.drives_count();

-- {bot: [wins, draws, losses]}, counted for the visitors
create or replace function public.drive_record() returns json
language sql stable security definer set search_path = '' as $$
  select coalesce(json_object_agg(bot, json_build_array(wins, draws, losses)), '{}'::json)
  from public.drive_totals where wins + draws + losses > 0;
$$;

-- adds one match and gives back the new record against that robot
create or replace function public.record_drive(
  bot text, net text, controls int, seed bigint, side int, result text, ticks int, log text
) returns json
language plpgsql security definer set search_path = '' as $$
#variable_conflict use_column
begin
  if bot is null or bot !~ '^[a-z0-9][a-z0-9.-]{0,39}$'
    or net is null or net !~ '^[0-9a-f]{8}$'
    or controls is null or controls not between 1 and 1000
    or seed is null or seed not between 1 and 4294967295
    or side is null or side not in (0, 1)
    or result is null or result not in ('win', 'draw', 'loss')
    or ticks is null or ticks not between 30 and 2700
    or log is null or length(log) not between 2 and 3000 or log !~ '^[A-Za-z0-9_-]+$'
  then
    raise exception 'not a match' using errcode = '22023';
  end if;
  -- far more than real visitors would make, so a script cannot fill the database
  if (select count(*) from public.drives d where d.at > now() - interval '1 minute') >= 200 then
    raise exception 'too many matches at once' using errcode = '54000';
  end if;
  insert into public.drives (bot, net, controls, seed, side, result, ticks, log)
  values (record_drive.bot, record_drive.net, record_drive.controls, record_drive.seed,
    record_drive.side, record_drive.result, record_drive.ticks, record_drive.log)
  on conflict do nothing; -- the same match sent twice counts once
  return (select json_build_array(t.wins, t.draws, t.losses)
    from public.drive_totals t where t.bot = record_drive.bot);
end $$;

create or replace function public.count_view(page text, source text, device text, arrival boolean)
returns void
language plpgsql security definer set search_path = '' as $$
#variable_conflict use_column
declare
  today date := (now() at time zone 'utc')::date;
begin
  if page is null or page !~ '^[a-z0-9][a-z0-9./-]{0,59}$'
    or source is null or source !~ '^[a-z0-9.-]{0,60}$'
    or device is null or device not in ('phone', 'tablet', 'computer')
  then
    return;
  end if;
  -- a day has a few hundred different rows at most. made-up ones stop here
  if not exists (select 1 from public.visits v where v.day = today and v.page = count_view.page
      and v.source = count_view.source and v.device = count_view.device)
    and (select count(*) from public.visits v where v.day = today) >= 3000
  then
    return;
  end if;
  insert into public.visits as v (day, page, source, device, arrivals, views)
  values (today, count_view.page, count_view.source, count_view.device, coalesce(arrival, false)::int, 1)
  on conflict (day, page, source, device) do update set
    arrivals = v.arrivals + excluded.arrivals, views = v.views + 1;
end $$;

revoke all on function public.drives_count() from public, anon, authenticated;
revoke all on function public.drive_record() from public;
revoke all on function public.record_drive(text, text, int, bigint, int, text, int, text) from public;
revoke all on function public.count_view(text, text, text, boolean) from public;
grant execute on function public.drive_record() to anon;
grant execute on function public.record_drive(text, text, int, bigint, int, text, int, text) to anon;
grant execute on function public.count_view(text, text, text, boolean) to anon;

-- for you, in the Table Editor: how the site is doing
create or replace view public.report_days with (security_invoker = true) as
  select day, sum(arrivals) as visits, sum(views) as page_views,
    sum(views) filter (where device = 'phone') as on_phones,
    sum(views) filter (where page = 'drive/started') as matches_started
  from public.visits group by day order by day desc;
create or replace view public.report_pages with (security_invoker = true) as
  select page, sum(views) as views, sum(views) filter (where day > current_date - 7) as last_7_days
  from public.visits group by page order by views desc;
create or replace view public.report_sources with (security_invoker = true) as
  select case source when '' then 'typed in or unknown' else source end as came_from,
    sum(arrivals) as visits
  from public.visits group by source having sum(arrivals) > 0 order by visits desc;
create or replace view public.report_drives with (security_invoker = true) as
  select bot, wins, draws, losses, wins + draws + losses as matches,
    round(100 * (wins + draws / 2.0) / nullif(wins + draws + losses, 0), 1) as visitors_share
  from public.drive_totals order by matches desc;
revoke all on public.report_days, public.report_pages, public.report_sources, public.report_drives
  from public, anon, authenticated;
